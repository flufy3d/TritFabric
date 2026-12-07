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

  // =======================================================================================
  // descriptor, validation, derived configuration
  // =======================================================================================
  tf_fpga_desc_t d;
  logic [6:0]  B;
  logic [15:0] K;
  logic [24:0] R;
  logic [5:0]  kk;              // top-k
  logic [3:0]  NT;              // 4-token tiles
  always_comb begin
    B  = d.batch_b[6:0];
    K  = d.cols_k[15:0];
    R  = d.rows_per_ch[24:0];
    kk = d.aux16[5:0];
    NT = 4'((B + 7'd3) >> 2);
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
  wire [24:0] ptq_bund = slot ? 25'd64 : (R + 25'(rpb) - 25'd1) / 25'(rpb);

  // activation lines per token, loader mode
  logic [8:0] lpt;
  logic [2:0] lmode;
  always_comb begin
    lpt   = 9'(K >> 7);
    lmode = 3'd0;
    if (is_ptq1) lmode = (fwht_in || fused) ? 3'd5 : 3'd0;
    else if (is_q4k || is_q6k) lmode = 3'd1;
    else if (is_raw) begin lmode = 3'd2; lpt = 9'((32'(K) + 32'd71) / 32'd72); end
    else if (is_for) begin lmode = 3'd3; lpt = 9'((32'(K) + 32'd63) / 32'd64); end
    else if (is_f32) begin lmode = 3'd4; lpt = 9'((32'(K) + 32'd35) / 32'd36); end
  end
  // expected word count per channel
  logic [31:0] exp_words;
  always_comb begin
    exp_words = 32'd0;
    if (is_ptq1) exp_words = fused ? 32'd4800 : slot ? ((proj == TF_PROJ_DOWN) ? 32'd1600 : 32'd3200) : 32'(ptq_bund) * 32'd25;
    else if (is_q4k) exp_words = 32'(R) * 32'(K >> 7);
    else if (is_q6k) exp_words = 32'((R + 25'd2) / 25'd3) * ((32'(K >> 8) * 32'd630 + 32'd71) / 32'd72);
    else if (is_raw) exp_words = 32'(R) * ((32'(K) + 32'd35) / 32'd36);
    else if (is_f32) exp_words = 32'(R) * ((32'(K) + 32'd17) / 32'd18);
  end
  wire [31:0] row_bytes = (lmode == 3'd0) ? 32'(K) * 32'd17 / 32'd16 :
                          (lmode == 3'd1) ? 32'(K) * 32'd73 / 32'd64 :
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
      if (32'(NT) * 32'(lpt) > (fused ? 32'd256 : 32'(ACT_DEPTH))) verr[TF_ERR_BAD_SHAPE] = 1'b1;
      if (!topk && 32'(B) * (fused ? 32'd1024 : 32'(R)) > 32'(OUT_WORDS_CH)) verr[TF_ERR_BAD_SHAPE] = 1'b1;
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
  logic          ar_re   [2];
  logic [8:0]    ar_addr [2];
  logic [1199:0] ar_data [2][4];
  for (genvar c = 0; c < 2; c++) begin : g_actc
    for (genvar b = 0; b < 4; b++) begin : g_actb
      tf_sdp_ram #(.W(ACT_LW), .D(ACT_DEPTH)) u_act (
        .clk(clk), .we(aw_v && aw_bank == 2'(b)), .waddr(aw_addr), .wdata(aw_data),
        .re(ar_re[c]), .raddr(ar_addr[c]), .rdata(ar_data[c][b])
      );
    end
  end
  logic [7:0] emax [64];
  logic       em_we;
  logic [5:0] em_tok;
  logic [7:0] em_val;
  always_ff @(posedge clk) if (em_we) emax[em_tok] <= em_val;

  // =======================================================================================
  // FSM signals
  // =======================================================================================
  typedef enum logic [4:0] {
    S_IDLE, S_CHECK, S_LOAD, S_LOADW, S_RUN, S_RUNW, S_SWIGLU, S_HWAIT, S_DOWN, S_DOWNW,
    S_TILE, S_TILEW, S_DUMP, S_OUT, S_OUTW, S_FIN
  } st_e;
  st_e st;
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
  tf_act_loader u_ld (
    .clk(clk), .rst_n(rst_n), .start(ld_start), .lmode(lmode), .K(K), .n_tok(B), .act_base(9'd0), .lpt(lpt),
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
    .clk(clk), .rst_n(rst_n), .src_h(as_src_h), .line_base(as_src_h ? 9'd256 : 9'd0),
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
    .clk(clk), .rst_n(rst_n), .start(str_start), .cfg_base(cfg_base), .cfg_words(cfg_words),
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

  for (genvar c = 0; c < 2; c++) begin : g_eng
    ternary_ptq1_core u_pt (
      .clk(clk), .rst_n(rst_n), .start(pt_start), .kmode(pt_kmode), .n_bundles(pt_nb), .rows(pt_rows),
      .n_tok(B), .ring_base(op_base[c] + ((down_phase) ? 32'd3200 : 32'd0)), .act_base(pt_abase), .gu_mode(pt_gu),
      .busy(pt_busy[c]), .done(pt_done[c]),
      .avail(avail[c]), .win_req(pt_wreq[c]), .win_base(pt_wbase[c]), .win_valid(win_valid[c]), .win_data(win_data[c]),
      .rel(pt_rel[c]), .act_re(pt_are[c]), .act_addr(pt_aaddr[c]), .act_rdata(ar_data[c]),
      .res_valid(pt_rv[c]), .res_mask(pt_rmask[c]), .res_tok(pt_rtok[c]), .res_row0(pt_rrow0[c]),
      .res_proj(pt_rproj[c]), .res_val(pt_rval[c])
    );
    dsp_quant_core u_dq (
      .clk(clk), .rst_n(rst_n), .start(dq_start), .mode(dq_mode), .rows(R), .kb(dq_kb), .kw(dq_kw),
      .n_tok(dq_ntok), .ring_base(op_base[c] + (topk ? 32'(tile) * 32'(cnt[c]) : 32'd0)),
      .word_count(32'(cnt[c])), .act_base(dq_abase), .act_lpt(lpt),
      .busy(dq_busy[c]), .done(dq_done[c]), .err_decode(dq_errd[c]), .err_count(dq_errc[c]),
      .avail(avail[c]), .win_req(dq_wreq[c]), .win_base(dq_wbase[c]), .win_valid(win_valid[c]), .win_data(win_data[c]),
      .rel(dq_rel[c]), .act_re(dq_are[c]), .act_addr(dq_aaddr[c]), .act_rdata(ar_data[c]),
      .em_tok(dq_emtok[c]), .em_val(dq_emval[c]),
      .res_valid(dq_rv[c]), .res_tok(dq_rtok[c]), .res_row(dq_rrow[c]), .res_val(dq_rval[c])
    );
    for (genvar q = 0; q < 4; q++) begin : g_em
      assign dq_emval[c][q] = emax[6'(dq_emtok[c][q]) + (topk ? 6'({tile, 2'b00}) : 6'd0)];
    end
    assign win_req[c]  = use_pt ? pt_wreq[c] : dq_wreq[c];
    assign win_base[c] = use_pt ? pt_wbase[c] : dq_wbase[c];
    assign ar_re[c]    = use_pt ? pt_are[c] : dq_are[c];
    assign ar_addr[c]  = use_pt ? pt_aaddr[c] : dq_aaddr[c];
  end

  // =======================================================================================
  // result RAMs (per channel: 8 word banks x 4096 x 32 b)
  // =======================================================================================
  localparam int OB = 8;
  localparam int OBD = OUT_WORDS_CH / OB;
  logic        ow_v   [2][4];
  logic [14:0] ow_a   [2][4];
  logic [31:0] ow_d   [2][4];
  logic [14:0] or_base [2];
  logic        or_re   [2];
  logic [31:0] or_q    [2][OB];
  logic [2:0]  or_rot  [2];
  logic [255:0] or_win [2];       // 8 words starting at or_base (latency 2)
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
          if (ow_v[c][i] && ow_a[c][i][2:0] == 3'(b)) begin
            we = 1'b1;
            wa = ow_a[c][i][14:3];
            wd = ow_d[c][i];
          end
      end
      logic [14:0] ra;
      assign ra = or_base[c] + 15'((3'(b) - or_base[c][2:0]) & 3'b111);
      tf_sdp_ram #(.W(32), .D(OBD)) u_or (
        .clk(clk), .we(we), .waddr(wa), .wdata(wd), .re(or_re[c]), .raddr(ra[14:3]), .rdata(or_q[c][b])
      );
    end
    always_ff @(posedge clk) begin
      or_rot[c] <= or_base[c][2:0];
      for (int j = 0; j < OB; j++) or_win[c][32*j +: 32] <= or_q[c][(or_rot[c] + 3'(j)) & 3'b111];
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
          else ow_a[c][i] = 15'(pt_rtok[c]) * 15'(fused ? 25'd1024 : R) + 15'(pt_rrow0[c]) + 15'(i);
        end
      end else if (topk) begin
        tk_push[c] = dq_rv[c] && (7'(dq_rtok[c]) < dq_ntok) && (dq_rrow[c] < R);
        tk_din[c]  = {dq_rtok[c], dq_rval[c], d.aux32 + (c == 1 ? 32'(R) : 32'd0) + 32'(dq_rrow[c])};
      end else begin
        ow_v[c][0] = dq_rv[c] && (7'(dq_rtok[c]) < B) && (dq_rrow[c] < R);
        ow_a[c][0] = 15'(dq_rtok[c]) * 15'(R) + 15'(dq_rrow[c]);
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
  logic [1:0]  tk_rd_list;
  logic [4:0]  tk_rd_pos;
  logic [31:0] tk_rd_val, tk_rd_idx;
  logic        tk_rd_ok;
  tf_topk_filter #(.NL(4), .KM(MAX_TOPK)) u_topk (
    .clk(clk), .rst_n(rst_n), .clear(tk_clear), .ins_valid(tk_ins), .ins_list(tk_dout[tk_sel][65:64]),
    .ins_val(tk_dout[tk_sel][63:32]), .ins_idx(tk_dout[tk_sel][31:0]),
    .rd_list(tk_rd_list), .rd_pos(tk_rd_pos), .rd_val(tk_rd_val), .rd_idx(tk_rd_idx), .rd_ok(tk_rd_ok)
  );

  // =======================================================================================
  // SwiGLU feeder (fused FFN): g / u pairs from the result RAMs, one element per cycle
  // =======================================================================================
  logic        sw_run;
  logic [5:0]  sw_t;
  logic [8:0]  sw_j;
  logic [1:0]  sw_v;
  logic [15:0] sw_tag [2];
  logic        sw_ch [2];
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
  logic [1:0]  os_v;
  logic [3:0]  os_n [2];
  logic        os_last [2];
  logic        os_ch [2];
  wire  [24:0] seg_len = topk ? 25'({kk, 1'b0}) : (fused ? 25'd1024 : R);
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
      or_base[topk ? 1'b0 : os_c] = 15'(os_t) * 15'(seg_len) + 15'(os_r);
    end
  end
  // SwiGLU data path
  always_ff @(posedge clk) begin
    sw_v      <= {sw_v[0], sw_run};
    sw_tag[0] <= {sw_t, 1'b0, sw_j};
    sw_tag[1] <= sw_tag[0];
    sw_ch[0]  <= sw_j[8];
    sw_ch[1]  <= sw_ch[0];
    if (!rst_n) sw_v <= 2'b00;
  end
  assign sg_v   = sw_v[1];
  assign sg_g   = or_win[sw_ch[1]][31:0];
  assign sg_u   = or_win[sw_ch[1]][63:32];
  assign sg_tag = sw_tag[1];

  // output FIFO (depth 4)
  logic [260:0] of_din, of_dout;
  logic         of_empty, of_push;
  always_ff @(posedge clk) begin
    os_v       <= {os_v[0], os_issue};
    os_n[0]    <= nwords;      os_n[1]    <= os_n[0];
    os_last[0] <= os_lastseg && (remain <= 25'd8); os_last[1] <= os_last[0];
    os_ch[0]   <= topk ? 1'b0 : os_c; os_ch[1] <= os_ch[0];
    if (!rst_n) os_v <= 2'b00;
  end
  assign of_push = os_v[1];
  assign of_din  = {os_last[1], os_n[1], or_win[os_ch[1]]};
  tf_fifo_reg #(.W(261), .D(4)) u_of (
    .clk(clk), .rst_n(rst_n), .push(of_push), .din(of_din), .pop(out_rd_valid && out_rd_ready), .dout(of_dout),
    .empty(of_empty), .full(), .count(of_cnt)
  );
  assign out_rd_valid  = !of_empty;
  assign out_rd_data   = of_dout[255:0];
  assign out_rd_nwords = of_dout[259:256];
  assign out_rd_last   = of_dout[260];
  always_ff @(posedge clk) begin
    os_infl <= os_infl + (os_issue ? 2'd1 : 2'd0) - (os_v[1] ? 2'd1 : 2'd0);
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
        st      <= S_CHECK;
      end
      S_CHECK: begin
        errs <= verr;
        str_started <= 1'b0;
        for (int c = 0; c < 2; c++) op_base[c] <= rel_r[c];
        if (verr != 32'd0 || is_nop) st <= S_FIN;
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
              rd_total[c]  <= 32'(cnt[c]) * (topk ? 32'(NT) : 32'd1);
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
          dq_kw    <= is_raw ? 16'((32'(K) + 32'd35) / 32'd36) : is_for ? (K >> 5) : 16'((32'(K) + 32'd17) / 32'd18);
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
      S_LOADW: if (!ld_busy && !ld_start && (lmode != 3'd5 || 32'(as_lines) == 32'(B) * 32'(K >> 7))) begin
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
        dq_start <= 1'b1;
        eng_done <= 2'b00;
        st       <= S_TILEW;
      end
      S_TILEW: if (eng_done == 2'b11 && !dq_start && tk_empty[0] && tk_empty[1] && !tk_ins) begin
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
            if (tile == NT - 4'd1) st <= S_OUT;
            else begin
              tile <= tile + 4'd1;
              st   <= S_TILE;
            end
          end else dmp_l <= dmp_l + 6'd1;
        end else dmp_p <= dmp_p + 5'd1;
      end
      S_OUT: begin
        os_run <= 1'b1;
        os_t   <= 6'd0;
        os_c   <= 1'b0;
        os_r   <= 25'd0;
        st     <= S_OUTW;
      end
      S_OUTW: begin
        if (os_issue) begin
          if (remain <= 25'd8) begin
            os_r <= 25'd0;
            if (topk || os_c) begin
              os_c <= 1'b0;
              if (7'(os_t) == B - 7'd1) os_run <= 1'b0;
              else os_t <= os_t + 6'd1;
            end else os_c <= 1'b1;
          end else os_r <= os_r + 25'd8;
        end
        if (!os_run && os_infl == 2'd0 && os_v == 2'b00 && of_empty) st <= S_FIN;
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
