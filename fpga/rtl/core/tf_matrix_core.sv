// TritFabric WP-2.2a - unified descriptor-driven dual-format streaming matrix core (top).
//
//   desc (TfFpgaDesc, 512 b) -> validate -> load activations (act_wr stream) -> stream weights
//   from both DDR4 channels (ddr_burst_streamer, identical Ch0 / Ch1 datapaths, no cross-channel
//   arbitration) through the per-channel engines (ternary_ptq1_core, dsp_quant_core) -> results
//   in per-channel result RAMs -> out_rd stream (host order) -> done {seq, err_flags, cycles}.
//
//   op                     engine / flow
//   OP_GEMM_PTQ1           ternary_ptq1_core; act Q8_0, or F32 + FL_FWHT_IN (FWHT-512 + Q8_0
//                          on chip); FL_SLOT_LAYOUT single projections read 25 of every 50 words
//                          (gate / up) or the 1600-word D region (down)
//      + FL_FUSED_FFN      x -> FWHT -> Q8_0 -> gate / up (results kept on chip, interleaved)
//                          -> h = silu(g) * u -> FWHT -> Q8_0 -> down -> B x 2048 outputs
//   OP_GEMM_Q4K / Q6K      dsp_quant_core integer path (act Q8_K)
//   OP_LM_HEAD_Q6K         Q6_K; with FL_TOPK one streamer pass per 4-token tile, results go to
//                          the Top-K filter (both channels), lists dumped per tile
//   OP_GEMM_BF16_FOR32 / BF16_RAW / F32   dsp_quant_core FP path (token-serial)
//   OP_NOP                 completion only
// DMA ops (H2D / D2H) belong to the WP-2.2b shell and are rejected here (ERR_BAD_OP).
//
// Output stream: for each token t: Ch0 rows then Ch1 rows (Top-K: k (value, index) pairs), as
// beats of up to 8 consecutive 32-bit words that never straddle a (token, channel) segment
// (out_rd_nwords = valid words, word 0 in [31:0]).

`default_nettype none

module tf_matrix_core #(
  parameter int RING_WORDS      = 2048,
  parameter int MAX_OUTSTANDING = 64
) (
  input  wire logic          clk,
  input  wire logic          rst_n,
  // descriptor
  input  wire logic          desc_valid,
  input  wire logic [511:0]  desc,
  output logic               desc_ready,
  // activation stream (256-bit DMA beats, wire order)
  input  wire logic          act_wr_valid,
  input  wire logic [255:0]  act_wr_data,
  output logic               act_wr_ready,
  // result stream
  output logic               out_rd_valid,
  input  wire logic          out_rd_ready,
  output logic [255:0]       out_rd_data,
  output logic [3:0]         out_rd_nwords,
  output logic               out_rd_last,
  // completion
  output logic               done,
  output logic [31:0]        done_seq,
  output logic [31:0]        err_flags,
  output logic [63:0]        cycles,
  output logic               busy,
  output logic [63:0]        cycle_counter,
  // DDR4 channel 0 (EMIF user clock domain)
  input  wire logic          ch0_clk,
  input  wire logic          ch0_rst_n,
  output logic [24:0]        ch0_addr,
  output logic               ch0_read,
  input  wire logic          ch0_ready,
  input  wire logic [575:0]  ch0_rdata,
  input  wire logic          ch0_rvalid,
  output logic [31:0]        ch0_rd_words,
  // DDR4 channel 1
  input  wire logic          ch1_clk,
  input  wire logic          ch1_rst_n,
  output logic [24:0]        ch1_addr,
  output logic               ch1_read,
  input  wire logic          ch1_ready,
  input  wire logic [575:0]  ch1_rdata,
  input  wire logic          ch1_rvalid,
  output logic [31:0]        ch1_rd_words
);
  import tf_abi_pkg::*;
  import tf_core_pkg::*;

  // local reset copies for the big blocks (WP-2.2b timing: the reset reaches them through
  // register stages; every block is idle long before / after a reset)
  logic rst_pt_n [2], rst_dq_n [2], rst_ld_n, rst_as_n, rst_tk_n, rst_str_n;
  for (genvar c = 0; c < 2; c++) begin : g_rst
    tf_pipe #(.W(1), .N(HOP_RST)) u_pt (.clk(clk), .d(rst_n), .q(rst_pt_n[c]));
    tf_pipe #(.W(1), .N(HOP_RST)) u_dq (.clk(clk), .d(rst_n), .q(rst_dq_n[c]));
  end
  tf_pipe #(.W(1), .N(HOP_RST)) u_rst_ld  (.clk(clk), .d(rst_n), .q(rst_ld_n));
  tf_pipe #(.W(1), .N(HOP_RST)) u_rst_as  (.clk(clk), .d(rst_n), .q(rst_as_n));
  tf_pipe #(.W(1), .N(HOP_RST)) u_rst_tk  (.clk(clk), .d(rst_n), .q(rst_tk_n));
  tf_pipe #(.W(1), .N(HOP_RST)) u_rst_str (.clk(clk), .d(rst_n), .q(rst_str_n));

  // =======================================================================================
  // descriptor, validation, derived configuration
  // =======================================================================================
  tf_fpga_desc_t d;
  logic [6:0]  B;
  logic [15:0] K;
  logic [24:0] R;
  logic [5:0]  kk;              // top-k
  logic [4:0]  NT;              // 4-token tiles (1..16: B = 61..64 needs the 5th bit)
  always_comb begin
    B  = d.batch_b[6:0];
    K  = d.cols_k[15:0];
    R  = d.rows_per_ch[24:0];
    kk = d.aux16[5:0];
    NT = 5'((B + 7'd3) >> 2);
  end
  wire [7:0]  op      = d.op;
  wire        is_nop  = (op == TF_OP_NOP);
  wire        is_ptq1 = (op == TF_OP_GEMM_PTQ1);
  wire        is_q4k  = (op == TF_OP_GEMM_Q4K);
  wire        is_q6k  = (op == TF_OP_GEMM_Q6K) || (op == TF_OP_LM_HEAD_Q6K);
  wire        is_lmh  = (op == TF_OP_LM_HEAD_Q6K);
  wire        is_for  = (op == TF_OP_GEMM_BF16_FOR32);
  wire        is_raw  = (op == TF_OP_GEMM_BF16_RAW);
  wire        is_f32  = (op == TF_OP_GEMM_F32);
  wire        is_dsp  = is_q4k | is_q6k | is_for | is_raw | is_f32;
  wire        fwht_in = d.flags[TF_FL_FWHT_IN];
  wire        fused   = is_ptq1 & d.flags[TF_FL_FUSED_FFN];
  wire        slot    = d.flags[TF_FL_SLOT_LAYOUT];
  wire [1:0]  proj    = d.flags[TF_FL_PROJ_MSB:TF_FL_PROJ_LSB];
  wire        topk    = is_lmh & d.flags[TF_FL_TOPK];
  wire [24:0] cnt [2];
  wire [31:0] adr [2];
  assign cnt[0] = d.ch0_word_count[24:0];
  assign cnt[1] = d.ch1_word_count[24:0];
  assign adr[0] = d.ch0_word_addr;
  assign adr[1] = d.ch1_word_addr;

  // PTQ1 geometry
  logic [1:0]  kmode;
  logic [5:0]  rpb;
  always_comb begin
    case (K)
      16'd1024: begin kmode = 2'd1; rpb = 6'd8; end
      16'd512:  begin kmode = 2'd2; rpb = 6'd16; end
      default:  begin kmode = 2'd0; rpb = 6'd4; end
    endcase
  end
  wire [25:0] ptq_sum = {1'b0, R} + 26'(rpb) - 26'd1;

  // ---- derived configuration: decode states S_DEC0 .. S_DEC4 (after d is captured) ---------------
  // No dividers (WP-2.2b timing closure): rpb is a power of two (shift), ceil(630 kb / 72) =
  // (35 kb + 3) >> 2 (exact identity), and the other quotients are exact reciprocal products
  // floor(x * m / 2^k), verified exhaustively over the operand range (see README):
  //   x / 72 (x < 2^17): m = 116509, k = 23;  x / 36: k = 22;  x / 18: k = 21  (same m)
  //   x / 3  (x < 2^26): m = 44739243, k = 27
  // Every product has registered operands and a registered result (one DSP step per state).
  //   S_DEC0  loader mode, sums, PTQ1 bundles, B * R, B * K/128, streamer passes
  //   S_DEC1  reciprocal products, streamer read totals
  //   S_DEC2  quotients, lines per token, expected-word-count factors
  //   S_DEC3  expected word count, NT * lpt
  //   S_DEC4  validation -> verr_r (S_CHECK acts on the registered result)
  logic [2:0]  lmode;          // loader mode
  logic [8:0]  lpt;            // activation lines per token
  logic [24:0] ptq_bund;       // PTQ1 bundles per channel
  logic [16:0] dc_x72, dc_x36, dc_x18;
  logic [25:0] dc_x3;
  logic [11:0] dc_b6;          // ceil(630 (K / 256) / 72)
  logic [31:0] dc_br;          // B * R
  logic [15:0] dc_bl;          // B * K / 128 (FWHT assist lines)
  logic [4:0]  dc_pass;        // streamer passes (top-k: NT)
  logic [33:0] dc_p72, dc_p36, dc_p18;
  logic [51:0] dc_p3;
  logic [31:0] dc_rdt [2];     // words the streamer reads per channel
  logic [15:0] kq36, kq18;     // ceil(K / 36), ceil(K / 18)
  logic [24:0] rows3;          // ceil(R / 3) (Q6_K bundles)
  logic [24:0] dc_ma;
  logic [11:0] dc_mb;
  logic [31:0] exp_words;      // expected word count per channel
  logic [13:0] dc_ntl;         // NT * lpt
  logic [31:0] verr_r;
  logic [14:0] r_rsel;         // result RAM token stride: fused ? 1024 : R (15-bit, as the address math)
  logic [24:0] r_seglen;       // output segment length: top-k ? 2k : fused ? 1024 : R
  wire [31:0] row_bytes = (lmode == 3'd0) ? (32'(K) * 32'd17) >> 4 :
                          (lmode == 3'd1) ? (32'(K) * 32'd73) >> 6 :
                          (lmode == 3'd2 || lmode == 3'd3) ? 32'(K) * 32'd2 : 32'(K) * 32'd4;

  logic [31:0] verr;
  always_comb begin
    verr = 32'd0;
    if (!(is_nop || is_ptq1 || is_dsp)) verr[TF_ERR_BAD_OP] = 1'b1;
    if (!is_nop) begin
      // activation format per op
      if (is_ptq1 && !((d.act_fmt == TF_ACT_Q8_0 && !fwht_in && !fused) || (d.act_fmt == TF_ACT_F32 && (fwht_in || fused))))
        verr[TF_ERR_BAD_OP] = 1'b1;
      if ((is_q4k || is_q6k) && d.act_fmt != TF_ACT_Q8_K) verr[TF_ERR_BAD_OP] = 1'b1;
      if ((is_for || is_raw) && d.act_fmt != TF_ACT_BF16) verr[TF_ERR_BAD_OP] = 1'b1;
      if (is_f32 && d.act_fmt != TF_ACT_F32) verr[TF_ERR_BAD_OP] = 1'b1;
      if (is_for && !d.flags[TF_FL_FOR32_DIR]) verr[TF_ERR_BAD_OP] = 1'b1;
      if (d.flags[TF_FL_TOPK] && !is_lmh) verr[TF_ERR_BAD_OP] = 1'b1;
      if (fused && !(fwht_in && slot)) verr[TF_ERR_BAD_OP] = 1'b1;
      if (!is_ptq1 && (fwht_in || d.flags[TF_FL_FUSED_FFN] || slot)) verr[TF_ERR_BAD_OP] = 1'b1;
      // shape
      if (d.batch_b == 16'd0 || d.batch_b > 16'(MAX_B)) verr[TF_ERR_BAD_SHAPE] = 1'b1;
      if (d.rows_per_ch == 32'd0 || d.cols_k == 32'd0 || d.cols_k > 32'd8192) verr[TF_ERR_BAD_SHAPE] = 1'b1;
      if (row_bytes[4:0] != 5'd0) verr[TF_ERR_BAD_SHAPE] = 1'b1;
      if (is_ptq1) begin
        if (!(K == 16'd512 || K == 16'd1024 || K == 16'd2048)) verr[TF_ERR_BAD_SHAPE] = 1'b1;
        if (fused && !(K == 16'd2048 && R == 25'd1024)) verr[TF_ERR_BAD_SHAPE] = 1'b1;
        if (slot && !fused && !(proj == TF_PROJ_DOWN ? (K == 16'd512 && R == 25'd1024) : (K == 16'd2048 && R == 25'd256)))
          verr[TF_ERR_BAD_SHAPE] = 1'b1;
        if (slot && proj == 2'd3) verr[TF_ERR_BAD_OP] = 1'b1;
        if ((fwht_in || fused) && K[8:0] != 9'd0) verr[TF_ERR_BAD_SHAPE] = 1'b1;
      end
      if ((is_q4k || is_q6k) && (K[7:0] != 8'd0 || K > 16'd4096)) verr[TF_ERR_BAD_SHAPE] = 1'b1;
      if (is_for && K[4:0] != 5'd0) verr[TF_ERR_BAD_SHAPE] = 1'b1;
      if (topk && (kk == 6'd0 || d.aux16 > 16'(MAX_TOPK))) verr[TF_ERR_BAD_SHAPE] = 1'b1;
      if (32'(dc_ntl) > (fused ? 32'd256 : 32'(ACT_DEPTH))) verr[TF_ERR_BAD_SHAPE] = 1'b1;
      if (!topk && (fused ? {15'd0, B, 10'd0} : dc_br) > 32'(OUT_WORDS_CH)) verr[TF_ERR_BAD_SHAPE] = 1'b1;
      if (is_for && R > 25'd4095) verr[TF_ERR_BAD_SHAPE] = 1'b1;
      // addresses / word counts
      for (int c = 0; c < 2; c++) begin
        if (adr[c][31:25] != 7'd0 || (32'(adr[c][24:0]) + 32'(cnt[c])) > 32'(TF_DDR_WORDS_PER_CH)
            || (c == 0 ? d.ch0_word_count[31:25] : d.ch1_word_count[31:25]) != 7'd0)
          verr[TF_ERR_BAD_ADDR] = 1'b1;
        if (!is_for && 32'(cnt[c]) != exp_words) verr[TF_ERR_WORD_COUNT] = 1'b1;
      end
    end
    if (verr != 32'd0) verr[TF_ERR_ANY] = 1'b1;
  end

  // =======================================================================================
  // activation memory (one copy per channel, 4 token banks each), exponent anchors
  // =======================================================================================
  logic          aw_v;
  logic [1:0]    aw_bank;
  logic [8:0]    aw_addr;
  logic [1199:0] aw_data;
  // line writes: one register stage, then one more per channel in front of its 4 banks (120
  // M20Ks each; WP-2.2b timing). The banks have output registers (read latency 2).
  logic          aw_v_q;
  logic [1:0]    aw_bank_q;
  logic [8:0]    aw_addr_q;
  logic [1199:0] aw_data_q;
  always_ff @(posedge clk) begin
    aw_v_q    <= aw_v;
    aw_bank_q <= aw_bank;
    aw_addr_q <= aw_addr;
    aw_data_q <= aw_data;
    if (!rst_n) aw_v_q <= 1'b0;
  end
  logic          ar_re   [2];
  logic [8:0]    ar_addr [2];
  logic [1199:0] ar_data [2][4];
  for (genvar c = 0; c < 2; c++) begin : g_actc
    logic          w_v;
    logic [1:0]    w_bank;
    logic [8:0]    w_addr;
    logic [1199:0] w_data;
    // 3 hop stages (WP-2.2b P2: with 2, one 1,212-bit hop of channel 1 was a 5.7 ns route). The
    // engines read a line >= 4 cycles after it is written: loader busy / as_lines -> FSM ->
    // command hop (HOP_CMD) -> engine issue -> request hop (HOP_AREQ).
    tf_pipe #(.W(1 + 2 + 9 + ACT_LW), .N(3)) u_aw (
      .clk(clk), .d({aw_v_q, aw_bank_q, aw_addr_q, aw_data_q}), .q({w_v, w_bank, w_addr, w_data})
    );
    for (genvar b = 0; b < 4; b++) begin : g_actb
      tf_sdp_ram #(.W(ACT_LW), .D(ACT_DEPTH), .OREG(1'b1)) u_act (
        .clk(clk), .we(w_v && w_bank == 2'(b)), .waddr(w_addr), .wdata(w_data),
        .re(ar_re[c]), .raddr(ar_addr[c]), .rdata(ar_data[c][b])
      );
    end
  end
  // per-token exponent anchors: written by the loader, one copy per DSP engine (g_eng)
  logic       em_we;
  logic [5:0] em_tok;
  logic [7:0] em_val;

  // =======================================================================================
  // FSM signals
  // =======================================================================================
  typedef enum logic [4:0] {
    S_IDLE, S_DEC0, S_DEC1, S_DEC2, S_DEC3, S_DEC4, S_CHECK, S_LOAD, S_LOADW, S_RUN, S_RUNW,
    S_SWIGLU, S_HWAIT, S_DOWN, S_DOWNW, S_TILE, S_TILEW, S_DUMP, S_OUT, S_OUTW, S_FIN
  } st_e;
  st_e st;

  // derived configuration (see S_DEC0 .. S_DEC4 above); quasi-static until the next descriptor
  always_ff @(posedge clk) begin
    case (st)
      S_DEC0: begin
        lmode    <= is_ptq1 ? ((fwht_in || fused) ? 3'd5 : 3'd0) : (is_q4k || is_q6k) ? 3'd1 :
                    is_raw ? 3'd2 : is_for ? 3'd3 : is_f32 ? 3'd4 : 3'd0;
        ptq_bund <= slot ? 25'd64 : (kmode == 2'd1) ? 25'(ptq_sum >> 3) :
                    (kmode == 2'd2) ? 25'(ptq_sum >> 4) : 25'(ptq_sum >> 2);
        dc_x72   <= {1'b0, K} + 17'd71;
        dc_x36   <= {1'b0, K} + 17'd35;
        dc_x18   <= {1'b0, K} + 17'd17;
        dc_x3    <= {1'b0, R} + 26'd2;
        dc_b6    <= 12'((16'(K[15:8]) * 16'd35 + 16'd3) >> 2);
        dc_br    <= 32'(B) * 32'(R);
        dc_bl    <= 16'(B) * 16'(K >> 7);
        dc_pass  <= topk ? NT : 5'd1;
        r_rsel   <= fused ? 15'd1024 : 15'(R);
        r_seglen <= topk ? 25'({kk, 1'b0}) : (fused ? 25'd1024 : R);
      end
      S_DEC1: begin
        dc_p72 <= dc_x72 * 34'd116509;
        dc_p36 <= dc_x36 * 34'd116509;
        dc_p18 <= dc_x18 * 34'd116509;
        dc_p3  <= dc_x3 * 52'd44739243;
        for (int c = 0; c < 2; c++) dc_rdt[c] <= 32'(cnt[c]) * 32'(dc_pass);
      end
      S_DEC2: begin
        kq36  <= 16'(dc_p36 >> 22);
        kq18  <= 16'(dc_p18 >> 21);
        rows3 <= 25'(dc_p3 >> 27);
        case (lmode)
          3'd2:    lpt <= 9'(dc_p72 >> 23);
          3'd3:    lpt <= 9'(({1'b0, K} + 17'd63) >> 6);
          3'd4:    lpt <= 9'(dc_p36 >> 22);
          default: lpt <= 9'(K >> 7);
        endcase
        dc_ma <= 25'd0;
        dc_mb <= 12'd0;
        if (is_ptq1) begin
          if (fused) begin
            dc_ma <= 25'd4800;
            dc_mb <= 12'd1;
          end else if (slot) begin
            dc_ma <= (proj == TF_PROJ_DOWN) ? 25'd1600 : 25'd3200;
            dc_mb <= 12'd1;
          end else begin
            dc_ma <= ptq_bund;
            dc_mb <= 12'd25;
          end
        end else if (is_q4k) begin
          dc_ma <= R;
          dc_mb <= 12'(K >> 7);
        end else if (is_q6k) begin
          dc_ma <= 25'(dc_p3 >> 27);
          dc_mb <= dc_b6;
        end else if (is_raw) begin
          dc_ma <= R;
          dc_mb <= 12'(dc_p36 >> 22);
        end else if (is_f32) begin
          dc_ma <= R;
          dc_mb <= 12'(dc_p18 >> 21);
        end
      end
      S_DEC3: begin
        exp_words <= 32'(dc_ma) * 32'(dc_mb);
        dc_ntl    <= 14'(NT) * 14'(lpt);
      end
      S_DEC4: verr_r <= verr;
      default: ;
    endcase
  end
  logic [31:0] errs;
  logic [63:0] t_start;
  logic [3:0]  tile;
  logic        gu_phase, down_phase;
  logic [31:0] op_base [2];
  logic [31:0] rel_r [2];
  logic [31:0] rd_total [2];      // words the streamer reads for this op, per channel
  logic        str_started;

  // =======================================================================================
  // activation loader + FWHT / SwiGLU assist
  // =======================================================================================
  logic         ld_start, ld_busy;
  logic         ld_lw_v;
  logic [1:0]   ld_lw_bank;
  logic [8:0]   ld_lw_addr;
  logic [1199:0] ld_lw_data;
  logic         fx_v;
  logic [127:0] fx_x;
  logic [15:0]  fx_tag;
  // command hop (WP-2.2b timing): the loader starts one cycle after ld_start; ld_start_h keeps
  // the FSM from reading its busy flag before that
  logic         ldc_start;
  logic [2:0]   ldc_lmode;
  logic [15:0]  ldc_K;
  logic [6:0]   ldc_B;
  logic [8:0]   ldc_lpt;
  logic [1:0]   ld_start_h;
  tf_pipe #(.W(1 + 3 + 16 + 7 + 9), .N(1)) u_ldc (
    .clk(clk), .d({ld_start, lmode, K, B, lpt}), .q({ldc_start, ldc_lmode, ldc_K, ldc_B, ldc_lpt})
  );
  always_ff @(posedge clk) begin
    ld_start_h <= {ld_start_h[0], ld_start};
    if (!rst_n) ld_start_h <= 2'b00;
  end
  tf_act_loader u_ld (
    .clk(clk), .rst_n(rst_ld_n), .start(ldc_start), .lmode(ldc_lmode), .K(ldc_K), .n_tok(ldc_B), .act_base(9'd0), .lpt(ldc_lpt),
    .act_valid(act_wr_valid), .act_data(act_wr_data), .act_ready(act_wr_ready),
    .lw_valid(ld_lw_v), .lw_bank(ld_lw_bank), .lw_addr(ld_lw_addr), .lw_data(ld_lw_data),
    .em_we(em_we), .em_tok(em_tok), .em_val(em_val),
    .fx_valid(fx_v), .fx_data(fx_x), .fx_tag(fx_tag), .busy(ld_busy)
  );
  logic         sg_v;
  logic [31:0]  sg_g, sg_u;
  logic [15:0]  sg_tag;
  logic         as_lw_v;
  logic [1:0]   as_lw_bank;
  logic [8:0]   as_lw_addr;
  logic [1199:0] as_lw_data;
  logic         as_src_h;
  fp32_assist_unit u_assist (
    .clk(clk), .rst_n(rst_as_n), .src_h(as_src_h), .line_base(as_src_h ? 9'd256 : 9'd0),
    .lines_per_tok(as_src_h ? 9'd4 : 9'(K >> 7)),
    .fx_valid(fx_v), .fx_data(fx_x), .fx_tag(fx_tag),
    .sg_valid(sg_v), .sg_g(sg_g), .sg_u(sg_u), .sg_tag(sg_tag),
    .lw_valid(as_lw_v), .lw_bank(as_lw_bank), .lw_addr(as_lw_addr), .lw_data(as_lw_data)
  );
  always_comb begin
    aw_v    = ld_lw_v | as_lw_v;
    aw_bank = as_lw_v ? as_lw_bank : ld_lw_bank;
    aw_addr = as_lw_v ? as_lw_addr : ld_lw_addr;
    aw_data = as_lw_v ? as_lw_data : ld_lw_data;
  end
  logic [15:0] as_lines;          // assist line writes in the current phase (FSM block)

  // =======================================================================================
  // DDR streamer
  // =======================================================================================
  logic         str_start;
  logic [24:0]  cfg_base [2];
  logic [31:0]  cfg_words [2];
  logic [15:0]  cfg_passes, cfg_seg_len, cfg_seg_stride;
  logic [31:0]  avail [2];
  logic         win_req [2];
  logic [31:0]  win_base [2];
  logic         win_valid [2];
  logic [2303:0] win_data [2];
  logic         ch_clk [2], ch_rst_n [2], ch_ready [2], ch_rvalid [2], ch_read [2];
  logic [24:0]  ch_addr [2];
  logic [575:0] ch_rdata [2];
  logic [31:0]  ch_rd_words [2];
  assign ch_clk[0] = ch0_clk;   assign ch_clk[1] = ch1_clk;
  assign ch_rst_n[0] = ch0_rst_n; assign ch_rst_n[1] = ch1_rst_n;
  assign ch_ready[0] = ch0_ready; assign ch_ready[1] = ch1_ready;
  assign ch_rvalid[0] = ch0_rvalid; assign ch_rvalid[1] = ch1_rvalid;
  assign ch_rdata[0] = ch0_rdata; assign ch_rdata[1] = ch1_rdata;
  assign ch0_addr = ch_addr[0]; assign ch1_addr = ch_addr[1];
  assign ch0_read = ch_read[0]; assign ch1_read = ch_read[1];
  assign ch0_rd_words = ch_rd_words[0]; assign ch1_rd_words = ch_rd_words[1];

  ddr_burst_streamer #(.RING_WORDS(RING_WORDS), .MAX_OUTSTANDING(MAX_OUTSTANDING)) u_str (
    .clk(clk), .rst_n(rst_str_n), .start(str_start), .cfg_base(cfg_base), .cfg_words(cfg_words),
    .cfg_passes(cfg_passes), .cfg_seg_len(cfg_seg_len), .cfg_seg_stride(cfg_seg_stride),
    .avail(avail), .rel(rel_r), .win_req(win_req), .win_base(win_base), .win_valid(win_valid), .win_data(win_data),
    .ch_clk(ch_clk), .ch_rst_n(ch_rst_n), .ch_addr(ch_addr), .ch_read(ch_read), .ch_ready(ch_ready),
    .ch_rdata(ch_rdata), .ch_rvalid(ch_rvalid), .ch_rd_words(ch_rd_words)
  );

  // =======================================================================================
  // per-channel engines
  // =======================================================================================
  logic        pt_start, dq_start;
  logic        pt_busy [2], pt_done [2], dq_busy [2], dq_done [2], dq_errd [2], dq_errc [2];
  logic        pt_wreq [2], dq_wreq [2];
  logic [31:0] pt_wbase [2], dq_wbase [2], pt_rel [2], dq_rel [2];
  logic        pt_are [2], dq_are [2];
  logic [8:0]  pt_aaddr [2], dq_aaddr [2];
  logic        pt_rv [2];
  logic [3:0]  pt_rmask [2];
  logic [5:0]  pt_rtok [2];
  logic [24:0] pt_rrow0 [2];
  logic        pt_rproj [2];
  logic [31:0] pt_rval [2][4];
  logic        dq_rv [2];
  logic [5:0]  dq_rtok [2];
  logic [24:0] dq_rrow [2];
  logic [31:0] dq_rval [2];
  logic [5:0]  dq_emtok [2][4];
  logic [7:0]  dq_emval [2][4];
  logic        use_pt;              // PTQ1 owns the ring / act ports this op
  logic [1:0]  pt_kmode;
  logic [15:0] pt_nb;
  logic [24:0] pt_rows;
  logic [8:0]  pt_abase;
  logic        pt_gu;
  logic [6:0]  dq_ntok;
  logic [8:0]  dq_abase;
  logic [2:0]  dq_mode;
  logic [15:0] dq_kb, dq_kw;
  logic [31:0] dq_rb [2];          // DSP engine ring base: op base (+ tile * words for Top-K tiles)
  logic [31:0] tile_acc [2];       // tile * words (mod 2^32), kept incrementally (WP-2.2b timing)
  logic [31:0] tile_acc_n [2];     // tile_acc + words, registered ahead of the tile step
  always_ff @(posedge clk) for (int c = 0; c < 2; c++) tile_acc_n[c] <= tile_acc[c] + 32'(cnt[c]);

  // Hop registers (tf_pipe, WP-2.2b timing; latencies in tf_core_pkg): every bus between an
  // engine and the core / ring / activation banks is registered with no logic in between.
  // Signals x_e are engine-side; the names without suffix are core-side.
  logic        win_req_m [2];
  logic [31:0] win_base_m [2];
  logic        ar_re_m [2];
  logic [8:0]  ar_addr_m [2];
  wire  [5:0]  em_off = topk ? 6'({tile, 2'b00}) : 6'd0;
  for (genvar c = 0; c < 2; c++) begin : g_eng
    // ---- PTQ1 engine ---------------------------------------------------------------------
    logic          ptc_start, ptc_gu;
    logic [1:0]    ptc_kmode;
    logic [15:0]   ptc_nb;
    logic [24:0]   ptc_rows;
    logic [6:0]    ptc_ntok;
    logic [31:0]   ptc_rb;
    logic [8:0]    ptc_abase;
    tf_pipe #(.W(1 + 2 + 16 + 25 + 7 + 32 + 9 + 1), .N(HOP_CMD)) u_ptc (
      .clk(clk),
      .d({pt_start, pt_kmode, pt_nb, pt_rows, B, op_base[c] + (down_phase ? 32'd3200 : 32'd0), pt_abase, pt_gu}),
      .q({ptc_start, ptc_kmode, ptc_nb, ptc_rows, ptc_ntok, ptc_rb, ptc_abase, ptc_gu})
    );
    logic [31:0]   pt_avail_e, pt_wbase_e, pt_rel_e;
    logic          pt_wreq_e, pt_wv_e, pt_are_e, pt_done_e;
    logic [2303:0] pt_wd_e;
    logic [8:0]    pt_aaddr_e;
    logic [1199:0] pt_ad_e [4];
    logic          pt_rv_e, pt_rproj_e;
    logic [3:0]    pt_rmask_e;
    logic [5:0]    pt_rtok_e;
    logic [24:0]   pt_rrow0_e;
    logic [31:0]   pt_rval_e [4];
    tf_pipe #(.W(32), .N(2)) u_pt_av (.clk(clk), .d(avail[c]), .q(pt_avail_e));
    tf_pipe #(.W(1 + 32), .N(1)) u_pt_wq (.clk(clk), .d({pt_wreq_e, pt_wbase_e}), .q({pt_wreq[c], pt_wbase[c]}));
    tf_pipe #(.W(1 + 2304), .N(HOP_WDAT)) u_pt_wd (.clk(clk), .d({win_valid[c], win_data[c]}), .q({pt_wv_e, pt_wd_e}));
    tf_pipe #(.W(1 + 9), .N(HOP_AREQ - 1)) u_pt_aq (.clk(clk), .d({pt_are_e, pt_aaddr_e}), .q({pt_are[c], pt_aaddr[c]}));
    for (genvar q = 0; q < 4; q++) begin : g_pt_ad
      tf_pipe #(.W(ACT_LW), .N(HOP_ADAT)) u_ad (.clk(clk), .d(ar_data[c][q]), .q(pt_ad_e[q]));
    end
    tf_pipe #(.W(32 + 1), .N(1)) u_pt_st (.clk(clk), .d({pt_rel_e, pt_done_e}), .q({pt_rel[c], pt_done[c]}));
    tf_pipe #(.W(1 + 4 + 6 + 25 + 1 + 128), .N(HOP_RES)) u_pt_rs (
      .clk(clk),
      .d({pt_rv_e, pt_rmask_e, pt_rtok_e, pt_rrow0_e, pt_rproj_e, pt_rval_e[3], pt_rval_e[2], pt_rval_e[1], pt_rval_e[0]}),
      .q({pt_rv[c], pt_rmask[c], pt_rtok[c], pt_rrow0[c], pt_rproj[c], pt_rval[c][3], pt_rval[c][2], pt_rval[c][1], pt_rval[c][0]})
    );
    ternary_ptq1_core u_pt (
      .clk(clk), .rst_n(rst_pt_n[c]), .start(ptc_start), .kmode(ptc_kmode), .n_bundles(ptc_nb), .rows(ptc_rows),
      .n_tok(ptc_ntok), .ring_base(ptc_rb), .act_base(ptc_abase), .gu_mode(ptc_gu),
      .busy(pt_busy[c]), .done(pt_done_e),
      .avail(pt_avail_e), .win_req(pt_wreq_e), .win_base(pt_wbase_e), .win_valid(pt_wv_e), .win_data(pt_wd_e),
      .rel(pt_rel_e), .act_re(pt_are_e), .act_addr(pt_aaddr_e), .act_rdata(pt_ad_e),
      .res_valid(pt_rv_e), .res_mask(pt_rmask_e), .res_tok(pt_rtok_e), .res_row0(pt_rrow0_e),
      .res_proj(pt_rproj_e), .res_val(pt_rval_e)
    );

    // ---- DSP engine ------------------------------------------------------------------------
    logic          dqc_start;
    logic [2:0]    dqc_mode;
    logic [24:0]   dqc_rows, dqc_rows3;
    logic [15:0]   dqc_kb, dqc_kw;
    logic [6:0]    dqc_ntok;
    logic [31:0]   dqc_rb, dqc_wc;
    logic [8:0]    dqc_abase, dqc_lpt;
    logic [5:0]    dqc_emoff;
    tf_pipe #(.W(1 + 3 + 25 + 25 + 16 + 16 + 7 + 32 + 32 + 9 + 9 + 6), .N(HOP_CMD)) u_dqc (
      .clk(clk),
      .d({dq_start, dq_mode, R, rows3, dq_kb, dq_kw, dq_ntok, dq_rb[c], 32'(cnt[c]), dq_abase, lpt, em_off}),
      .q({dqc_start, dqc_mode, dqc_rows, dqc_rows3, dqc_kb, dqc_kw, dqc_ntok, dqc_rb, dqc_wc, dqc_abase, dqc_lpt, dqc_emoff})
    );
    logic [31:0]   dq_avail_e, dq_wbase_e, dq_rel_e;
    logic          dq_wreq_e, dq_wv_e, dq_are_e, dq_done_e, dq_errd_e, dq_errc_e;
    logic [2303:0] dq_wd_e;
    logic [8:0]    dq_aaddr_e;
    logic [1199:0] dq_ad_e [4];
    logic          dq_rv_e;
    logic [5:0]    dq_rtok_e;
    logic [24:0]   dq_rrow_e;
    logic [31:0]   dq_rval_e;
    tf_pipe #(.W(32), .N(2)) u_dq_av (.clk(clk), .d(avail[c]), .q(dq_avail_e));
    tf_pipe #(.W(1 + 32), .N(1)) u_dq_wq (.clk(clk), .d({dq_wreq_e, dq_wbase_e}), .q({dq_wreq[c], dq_wbase[c]}));
    tf_pipe #(.W(1 + 2304), .N(HOP_WDAT)) u_dq_wd (.clk(clk), .d({win_valid[c], win_data[c]}), .q({dq_wv_e, dq_wd_e}));
    tf_pipe #(.W(1 + 9), .N(HOP_AREQ - 1)) u_dq_aq (.clk(clk), .d({dq_are_e, dq_aaddr_e}), .q({dq_are[c], dq_aaddr[c]}));
    for (genvar q = 0; q < 4; q++) begin : g_dq_ad
      tf_pipe #(.W(ACT_LW), .N(HOP_ADAT)) u_ad (.clk(clk), .d(ar_data[c][q]), .q(dq_ad_e[q]));
    end
    tf_pipe #(.W(32 + 3), .N(1)) u_dq_st (
      .clk(clk), .d({dq_rel_e, dq_done_e, dq_errd_e, dq_errc_e}), .q({dq_rel[c], dq_done[c], dq_errd[c], dq_errc[c]})
    );
    tf_pipe #(.W(1 + 6 + 25 + 32), .N(HOP_RES)) u_dq_rs (
      .clk(clk), .d({dq_rv_e, dq_rtok_e, dq_rrow_e, dq_rval_e}), .q({dq_rv[c], dq_rtok[c], dq_rrow[c], dq_rval[c]})
    );
    // exponent anchors: engine-local copy (registers), written by the loader through 2 stages
    logic       emw_v;
    logic [5:0] emw_tok;
    logic [7:0] emw_val;
    tf_pipe #(.W(1 + 6 + 8), .N(2)) u_emw (.clk(clk), .d({em_we, em_tok, em_val}), .q({emw_v, emw_tok, emw_val}));
    (* ramstyle = "logic" *) logic [7:0] emax [64];
    always_ff @(posedge clk) if (emw_v) emax[emw_tok] <= emw_val;
    for (genvar q = 0; q < 4; q++) begin : g_em
      // registered lookup: the engine presents the token one stage ahead (WP-2.2b timing)
      always_ff @(posedge clk) dq_emval[c][q] <= emax[6'(dq_emtok[c][q]) + dqc_emoff];
    end
    dsp_quant_core u_dq (
      .clk(clk), .rst_n(rst_dq_n[c]), .start(dqc_start), .mode(dqc_mode), .rows(dqc_rows), .rows3(dqc_rows3),
      .kb(dqc_kb), .kw(dqc_kw), .n_tok(dqc_ntok), .ring_base(dqc_rb),
      .word_count(dqc_wc), .act_base(dqc_abase), .act_lpt(dqc_lpt),
      .busy(dq_busy[c]), .done(dq_done_e), .err_decode(dq_errd_e), .err_count(dq_errc_e),
      .avail(dq_avail_e), .win_req(dq_wreq_e), .win_base(dq_wbase_e), .win_valid(dq_wv_e), .win_data(dq_wd_e),
      .rel(dq_rel_e), .act_re(dq_are_e), .act_addr(dq_aaddr_e), .act_rdata(dq_ad_e),
      .em_tok(dq_emtok[c]), .em_val(dq_emval[c]),
      .res_valid(dq_rv_e), .res_tok(dq_rtok_e), .res_row(dq_rrow_e), .res_val(dq_rval_e)
    );

    // ---- owner mux (use_pt is quasi-static), then the core-side request registers ---------------
    logic use_pt_l;                 // local copy (quasi-static, set long before an engine starts)
    tf_pipe #(.W(1), .N(1)) u_up (.clk(clk), .d(use_pt), .q(use_pt_l));
    assign win_req_m[c]  = use_pt_l ? pt_wreq[c] : dq_wreq[c];
    assign win_base_m[c] = use_pt_l ? pt_wbase[c] : dq_wbase[c];
    assign ar_re_m[c]    = use_pt_l ? pt_are[c] : dq_are[c];
    assign ar_addr_m[c]  = use_pt_l ? pt_aaddr[c] : dq_aaddr[c];
    tf_pipe #(.W(1 + 32), .N(HOP_WREQ - 1)) u_wq (.clk(clk), .d({win_req_m[c], win_base_m[c]}), .q({win_req[c], win_base[c]}));
    tf_pipe #(.W(1 + 9), .N(1)) u_aq (.clk(clk), .d({ar_re_m[c], ar_addr_m[c]}), .q({ar_re[c], ar_addr[c]}));
  end

  // =======================================================================================
  // result RAMs (per channel: 8 word banks x 4096 x 32 b)
  // =======================================================================================
  localparam int OB = 8;
  localparam int OBD = OUT_WORDS_CH / OB;
  logic        ow_v   [2][4];
  logic [14:0] ow_a   [2][4];
  logic [31:0] ow_d   [2][4];
  logic        owr_v  [2][4];       // registered write requests (WP-2.2b timing)
  logic [14:0] owr_a  [2][4];
  logic [31:0] owr_d  [2][4];
  logic [14:0] or_base [2];
  logic        or_re   [2];
  logic [14:0] orr_base [2];        // registered read requests (WP-2.2b timing)
  logic        orr_re   [2];
  logic [31:0] or_q    [2][OB];
  logic [2:0]  or_rot  [2];
  logic [255:0] or_win [2];       // 8 words starting at or_base (latency 3)
  for (genvar c = 0; c < 2; c++) begin : g_out
    for (genvar b = 0; b < OB; b++) begin : g_ob
      logic        we;
      logic [11:0] wa;
      logic [31:0] wd;
      always_comb begin
        we = 1'b0;
        wa = '0;
        wd = '0;
        for (int i = 0; i < 4; i++)
          if (owr_v[c][i] && owr_a[c][i][2:0] == 3'(b)) begin
            we = 1'b1;
            wa = owr_a[c][i][14:3];
            wd = owr_d[c][i];
          end
      end
      logic [14:0] ra;
      assign ra = orr_base[c] + 15'((3'(b) - orr_base[c][2:0]) & 3'b111);
      tf_sdp_ram #(.W(32), .D(OBD)) u_or (
        .clk(clk), .we(we), .waddr(wa), .wdata(wd), .re(orr_re[c]), .raddr(ra[14:3]), .rdata(or_q[c][b])
      );
    end
    always_ff @(posedge clk) begin
      owr_v[c]    <= ow_v[c];
      owr_a[c]    <= ow_a[c];
      owr_d[c]    <= ow_d[c];
      orr_re[c]   <= or_re[c];
      orr_base[c] <= or_base[c];
      or_rot[c]   <= orr_base[c][2:0];
      for (int j = 0; j < OB; j++) or_win[c][32*j +: 32] <= or_q[c][(or_rot[c] + 3'(j)) & 3'b111];
      if (!rst_n) begin
        for (int i = 0; i < 4; i++) owr_v[c][i] <= 1'b0;
        orr_re[c] <= 1'b0;
      end
    end
  end

  // result routing
  logic        tk_push [2];
  logic [69:0] tk_din  [2];
  logic        dump_v;
  logic [14:0] dump_a;
  logic [31:0] dump_val, dump_idx;
  for (genvar c = 0; c < 2; c++) begin : g_route
    always_comb begin
      for (int i = 0; i < 4; i++) begin
        ow_v[c][i] = 1'b0;
        ow_a[c][i] = '0;
        ow_d[c][i] = '0;
      end
      tk_push[c] = 1'b0;
      tk_din[c]  = '0;
      if (use_pt) begin
        for (int i = 0; i < 4; i++) begin
          ow_v[c][i] = pt_rv[c] && pt_rmask[c][i];
          ow_d[c][i] = pt_rval[c][i];
          if (gu_phase) ow_a[c][i] = 15'(pt_rtok[c]) * 15'd512 + 15'({pt_rrow0[c][13:0] + 14'(i), 1'b0}) + 15'(pt_rproj[c]);
          else ow_a[c][i] = 15'(pt_rtok[c]) * r_rsel + 15'(pt_rrow0[c]) + 15'(i);
        end
      end else if (topk) begin
        tk_push[c] = dq_rv[c] && (7'(dq_rtok[c]) < dq_ntok) && (dq_rrow[c] < R);
        tk_din[c]  = {dq_rtok[c], dq_rval[c], d.aux32 + (c == 1 ? 32'(R) : 32'd0) + 32'(dq_rrow[c])};
      end else begin
        ow_v[c][0] = dq_rv[c] && (7'(dq_rtok[c]) < B) && (dq_rrow[c] < R);
        ow_a[c][0] = 15'(dq_rtok[c]) * r_rsel + 15'(dq_rrow[c]);      // (never fused: r_rsel = R)
        ow_d[c][0] = dq_rval[c];
      end
      if (c == 0 && dump_v) begin   // Top-K dump -> result RAM 0
        ow_v[c][2] = 1'b1; ow_a[c][2] = dump_a;          ow_d[c][2] = dump_val;
        ow_v[c][3] = 1'b1; ow_a[c][3] = dump_a + 15'd1;  ow_d[c][3] = dump_idx;
      end
    end
  end

  // =======================================================================================
  // Top-K (LM_HEAD): 4 lists = the 4 tokens of the current tile
  // =======================================================================================
  logic [69:0] tk_dout [2];
  logic        tk_empty [2], tk_pop [2];
  for (genvar c = 0; c < 2; c++) begin : g_tkq
    tf_fifo_reg #(.W(70), .D(16)) u_tkq (
      .clk(clk), .rst_n(rst_n), .push(tk_push[c]), .din(tk_din[c]), .pop(tk_pop[c]), .dout(tk_dout[c]),
      .empty(tk_empty[c]), .full(), .count()
    );
  end
  logic tk_rr;
  logic tk_ins;
  logic tk_sel;
  always_comb begin
    tk_sel = (!tk_empty[tk_rr]) ? tk_rr : ~tk_rr;
    tk_ins = !tk_empty[0] || !tk_empty[1];
    tk_pop[0] = tk_ins && (tk_sel == 1'b0);
    tk_pop[1] = tk_ins && (tk_sel == 1'b1);
  end
  always_ff @(posedge clk) begin
    if (tk_ins) tk_rr <= ~tk_sel;
    if (!rst_n) tk_rr <= 1'b0;
  end
  logic        tk_clear;
  logic        tk_busy;
  logic [1:0]  tk_rd_list;
  logic [4:0]  tk_rd_pos;
  logic [31:0] tk_rd_val, tk_rd_idx;
  logic        tk_rd_ok;
  tf_topk_filter #(.NL(4), .KM(MAX_TOPK)) u_topk (
    .clk(clk), .rst_n(rst_tk_n), .clear(tk_clear), .ins_valid(tk_ins), .ins_list(tk_dout[tk_sel][65:64]),
    .ins_val(tk_dout[tk_sel][63:32]), .ins_idx(tk_dout[tk_sel][31:0]), .ins_busy(tk_busy),
    .rd_list(tk_rd_list), .rd_pos(tk_rd_pos), .rd_val(tk_rd_val), .rd_idx(tk_rd_idx), .rd_ok(tk_rd_ok)
  );

  // =======================================================================================
  // SwiGLU feeder (fused FFN): g / u pairs from the result RAMs, one element per cycle
  // =======================================================================================
  logic        sw_run;
  logic [5:0]  sw_t;
  logic [8:0]  sw_j;
  logic [2:0]  sw_v;
  logic [15:0] sw_tag [3];
  logic        sw_ch [3];
  // =======================================================================================
  // output stream
  // =======================================================================================
  logic        os_run;
  logic [5:0]  os_t;
  logic        os_c;
  logic [24:0] os_r;
  logic [24:0] os_len;
  logic [1:0]  os_infl;
  logic [2:0]  of_cnt;
  logic [2:0]  os_v;
  logic [3:0]  os_n [3];
  logic        os_last [3];
  logic        os_ch [3];
  logic [14:0] os_tbase;          // os_t * seg_len (mod 2^15), kept incrementally
  wire  [24:0] seg_len = r_seglen;
  wire  [24:0] remain  = seg_len - os_r;
  wire  [3:0]  nwords  = (remain >= 25'd8) ? 4'd8 : 4'(remain);
  wire         os_lastseg = (7'(os_t) == B - 7'd1) && (topk || os_c);
  wire         os_issue = os_run && (3'(of_cnt) + 3'(os_infl) < 3'd4);
  // read port sharing: output stream or SwiGLU feeder
  always_comb begin
    for (int c = 0; c < 2; c++) begin
      or_re[c]   = 1'b0;
      or_base[c] = '0;
    end
    if (sw_run) begin
      or_re[sw_j[8]]   = 1'b1;
      or_base[sw_j[8]] = 15'(sw_t) * 15'd512 + 15'({sw_j[7:0], 1'b0});
    end else if (os_issue) begin
      or_re[topk ? 1'b0 : os_c]   = 1'b1;
      or_base[topk ? 1'b0 : os_c] = os_tbase + 15'(os_r);
    end
  end
  // SwiGLU data path
  always_ff @(posedge clk) begin
    sw_v      <= {sw_v[1:0], sw_run};
    sw_tag[0] <= {sw_t, 1'b0, sw_j};
    sw_tag[1] <= sw_tag[0];
    sw_tag[2] <= sw_tag[1];
    sw_ch[0]  <= sw_j[8];
    sw_ch[1]  <= sw_ch[0];
    sw_ch[2]  <= sw_ch[1];
    if (!rst_n) sw_v <= 3'b000;
  end
  assign sg_v   = sw_v[2];
  assign sg_g   = or_win[sw_ch[2]][31:0];
  assign sg_u   = or_win[sw_ch[2]][63:32];
  assign sg_tag = sw_tag[2];

  // output FIFO (depth 4)
  logic [260:0] of_din, of_dout;
  logic         of_empty, of_push;
  always_ff @(posedge clk) begin
    os_v       <= {os_v[1:0], os_issue};
    os_n[0]    <= nwords;      os_n[1]    <= os_n[0];    os_n[2]    <= os_n[1];
    os_last[0] <= os_lastseg && (remain <= 25'd8); os_last[1] <= os_last[0]; os_last[2] <= os_last[1];
    os_ch[0]   <= topk ? 1'b0 : os_c; os_ch[1] <= os_ch[0]; os_ch[2] <= os_ch[1];
    if (!rst_n) os_v <= 3'b000;
  end
  assign of_push = os_v[2];
  assign of_din  = {os_last[2], os_n[2], or_win[os_ch[2]]};
  tf_fifo_reg #(.W(261), .D(4)) u_of (
    .clk(clk), .rst_n(rst_n), .push(of_push), .din(of_din), .pop(out_rd_valid && out_rd_ready), .dout(of_dout),
    .empty(of_empty), .full(), .count(of_cnt)
  );
  assign out_rd_valid  = !of_empty;
  assign out_rd_data   = of_dout[255:0];
  assign out_rd_nwords = of_dout[259:256];
  assign out_rd_last   = of_dout[260];
  always_ff @(posedge clk) begin
    os_infl <= os_infl + (os_issue ? 2'd1 : 2'd0) - (os_v[2] ? 2'd1 : 2'd0);
    if (!rst_n) os_infl <= 2'd0;
  end

  // =======================================================================================
  // control FSM
  // =======================================================================================
  logic [1:0] eng_done;
  logic [63:0] cyc;
  logic [5:0]  dmp_l;
  logic [4:0]  dmp_p;
  assign cycle_counter = cyc;
  assign desc_ready = (st == S_IDLE);
  assign busy = (st != S_IDLE);
  assign tk_rd_list = dmp_l[1:0];
  assign tk_rd_pos  = dmp_p;

  always_ff @(posedge clk) begin
    cyc       <= cyc + 64'd1;
    done      <= 1'b0;
    ld_start  <= 1'b0;
    str_start <= 1'b0;
    pt_start  <= 1'b0;
    dq_start  <= 1'b0;
    tk_clear  <= 1'b0;
    dump_v    <= 1'b0;
    if (as_lw_v) as_lines <= as_lines + 16'd1;
    // engine done latches
    for (int c = 0; c < 2; c++)
      if ((use_pt ? pt_done[c] : dq_done[c])) eng_done[c] <= 1'b1;
    // ring release follows the active engine
    for (int c = 0; c < 2; c++)
      if (st == S_RUNW || st == S_DOWNW || st == S_TILEW) rel_r[c] <= use_pt ? pt_rel[c] : dq_rel[c];
    // FOR32 decode errors are sticky for the op
    for (int c = 0; c < 2; c++) begin
      if (dq_errd[c] && is_for && st != S_IDLE) errs[TF_ERR_FOR32_DECODE] <= 1'b1;
      if (dq_errc[c] && is_for && st != S_IDLE) errs[TF_ERR_WORD_COUNT] <= 1'b1;
    end

    case (st)
      S_IDLE: if (desc_valid) begin
        d       <= tf_fpga_desc_t'(desc);
        t_start <= cyc;
        st      <= S_DEC0;
      end
      S_DEC0: st <= S_DEC1;
      S_DEC1: st <= S_DEC2;
      S_DEC2: st <= S_DEC3;
      S_DEC3: st <= S_DEC4;
      S_DEC4: st <= S_CHECK;
      S_CHECK: begin
        errs <= verr_r;
        str_started <= 1'b0;
        for (int c = 0; c < 2; c++) begin
          op_base[c]  <= rel_r[c];
          dq_rb[c]    <= rel_r[c];
          tile_acc[c] <= 32'd0;
        end
        if (verr_r != 32'd0 || is_nop) st <= S_FIN;
        else begin
          ld_start   <= 1'b1;
          as_src_h   <= 1'b0;
          gu_phase   <= fused;
          down_phase <= 1'b0;
          use_pt     <= is_ptq1;
          tile       <= 4'd0;
          // streamer configuration (quasi-static until the op ends)
          for (int c = 0; c < 2; c++) begin
            if (is_ptq1 && slot && !fused && proj != TF_PROJ_DOWN) begin
              cfg_base[c]  <= adr[c][24:0] + ((proj == TF_PROJ_UP) ? 25'd25 : 25'd0);
              cfg_words[c] <= 32'd1600;
              rd_total[c]  <= 32'd1600;
            end else begin
              cfg_base[c]  <= adr[c][24:0];
              cfg_words[c] <= 32'(cnt[c]);
              rd_total[c]  <= dc_rdt[c];
            end
          end
          cfg_passes     <= topk ? 16'(NT) : 16'd1;
          cfg_seg_len    <= (is_ptq1 && slot && !fused && proj != TF_PROJ_DOWN) ? 16'd25 : 16'd0;
          cfg_seg_stride <= 16'd50;
          // engine configuration
          pt_kmode <= fused ? 2'd0 : kmode;
          pt_nb    <= fused ? 16'd128 : 16'(ptq_bund);
          pt_rows  <= fused ? 25'd256 : R;
          pt_abase <= 9'd0;
          pt_gu    <= fused;
          dq_mode  <= is_q4k ? 3'd0 : is_q6k ? 3'd1 : is_raw ? 3'd2 : is_for ? 3'd3 : 3'd4;
          dq_kb    <= K >> 8;
          dq_kw    <= is_raw ? kq36 : is_for ? (K >> 5) : kq18;
          dq_ntok  <= topk ? ((B > 7'd4) ? 7'd4 : B) : B;
          dq_abase <= 9'd0;
          st       <= S_LOAD;
        end
      end
      S_LOAD: begin
        // weights start streaming while activations load
        str_start   <= 1'b1;
        str_started <= 1'b1;
        as_lines  <= 16'd0;
        st        <= S_LOADW;
      end
      S_LOADW: if (!ld_busy && !ld_start && ld_start_h == 2'b00 && (lmode != 3'd5 || as_lines == dc_bl)) begin
        eng_done <= 2'b00;
        if (topk) begin
          st <= S_TILE;
        end else begin
          pt_start <= use_pt;
          dq_start <= !use_pt;
          st       <= S_RUNW;
        end
      end
      S_RUNW: if (eng_done == 2'b11 && !pt_start && !dq_start) begin
        if (fused) begin
          gu_phase <= 1'b0;
          sw_run   <= 1'b1;
          sw_t     <= 6'd0;
          sw_j     <= 9'd0;
          as_src_h <= 1'b1;
          as_lines <= 16'd0;
          st       <= S_SWIGLU;
        end else begin
          st <= S_OUT;
        end
      end
      S_SWIGLU: begin
        // one (g, u) pair per cycle for every token
        if (sw_j == 9'd511) begin
          sw_j <= 9'd0;
          if (7'(sw_t) == B - 7'd1) begin
            sw_run <= 1'b0;
            st     <= S_HWAIT;
          end else sw_t <= sw_t + 6'd1;
        end else sw_j <= sw_j + 9'd1;
      end
      S_HWAIT: if (32'(as_lines) == 32'(B) * 32'd4) begin
        down_phase <= 1'b1;
        pt_kmode   <= 2'd2;
        pt_nb      <= 16'd64;
        pt_rows    <= 25'd1024;
        pt_abase   <= 9'd256;
        pt_gu      <= 1'b0;
        eng_done   <= 2'b00;
        st         <= S_DOWN;
      end
      S_DOWN: begin
        pt_start <= 1'b1;
        st       <= S_DOWNW;
      end
      S_DOWNW: if (eng_done == 2'b11 && !pt_start) st <= S_OUT;
      S_TILE: begin
        tk_clear <= 1'b1;
        dq_ntok  <= ((B - 7'({tile, 2'b00})) > 7'd4) ? 7'd4 : (B - 7'({tile, 2'b00}));
        dq_abase <= 9'(tile) * lpt;
        for (int c = 0; c < 2; c++) dq_rb[c] <= op_base[c] + tile_acc[c];
        dq_start <= 1'b1;
        eng_done <= 2'b00;
        st       <= S_TILEW;
      end
      S_TILEW: if (eng_done == 2'b11 && !dq_start && tk_empty[0] && tk_empty[1] && !tk_ins && !tk_busy) begin
        dmp_l <= 6'd0;
        dmp_p <= 5'd0;
        st    <= S_DUMP;
      end
      S_DUMP: begin
        // list l -> token 4*tile + l; k pairs -> result RAM 0 at t * 2k
        if (7'({tile, 2'b00}) + 7'(dmp_l) < B) begin
          dump_v   <= 1'b1;
          dump_a   <= 15'(7'({tile, 2'b00}) + 7'(dmp_l)) * 15'({kk, 1'b0}) + 15'({dmp_p, 1'b0});
          dump_val <= tk_rd_val;
          dump_idx <= tk_rd_idx;
        end
        if (dmp_p == 5'(kk - 6'd1)) begin
          dmp_p <= 5'd0;
          if (dmp_l == 6'd3) begin
            if ({1'b0, tile} == NT - 5'd1) st <= S_OUT;
            else begin
              tile <= tile + 4'd1;
              for (int c = 0; c < 2; c++) tile_acc[c] <= tile_acc_n[c];
              st   <= S_TILE;
            end
          end else dmp_l <= dmp_l + 6'd1;
        end else dmp_p <= dmp_p + 5'd1;
      end
      S_OUT: begin
        os_run   <= 1'b1;
        os_t     <= 6'd0;
        os_tbase <= 15'd0;
        os_c     <= 1'b0;
        os_r     <= 25'd0;
        st       <= S_OUTW;
      end
      S_OUTW: begin
        if (os_issue) begin
          if (remain <= 25'd8) begin
            os_r <= 25'd0;
            if (topk || os_c) begin
              os_c <= 1'b0;
              if (7'(os_t) == B - 7'd1) os_run <= 1'b0;
              else begin
                os_t     <= os_t + 6'd1;
                os_tbase <= os_tbase + 15'(seg_len);
              end
            end else os_c <= 1'b1;
          end else os_r <= os_r + 25'd8;
        end
        if (!os_run && os_infl == 2'd0 && os_v == 3'b000 && of_empty) st <= S_FIN;
      end
      S_FIN: begin
        // every word the streamer read for this op is released (also after decode errors)
        for (int c = 0; c < 2; c++)
          if (str_started) rel_r[c] <= op_base[c] + rd_total[c];
        done      <= 1'b1;
        done_seq  <= d.seq_id;
        err_flags <= (errs != 32'd0) ? (errs | (32'd1 << TF_ERR_ANY)) : 32'd0;
        cycles    <= cyc - t_start;
        st        <= S_IDLE;
      end
      default: st <= S_IDLE;
    endcase

    if (!rst_n) begin
      st        <= S_IDLE;
      cyc       <= 64'd0;
      done      <= 1'b0;
      errs      <= 32'd0;
      sw_run    <= 1'b0;
      os_run    <= 1'b0;
      as_lines  <= 16'd0;
      str_started <= 1'b0;
      use_pt    <= 1'b0;
      gu_phase  <= 1'b0;
      down_phase <= 1'b0;
      as_src_h  <= 1'b0;
      eng_done  <= 2'b00;
      for (int c = 0; c < 2; c++) begin
        rel_r[c]   <= 32'd0;
        op_base[c] <= 32'd0;
      end
    end
  end
endmodule

`default_nettype wire
