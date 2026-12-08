// TritFabric WP-2.2b - BAR0 register file, descriptor ring and single-doorbell executor
// (PCIe core clock domain). Frozen ABI 1.0: fpga/spec/ddr4_map_and_abi.md, fpga/rtl/tf_abi_pkg.sv.
//
// Flow: host writes TfFpgaDesc entries into its pinned ring, then DOORBELL = tail. The prefetcher
// reads up to 8 descriptors per H2D request (2 beats each) into an 8-deep descriptor FIFO;
// RING_HEAD is the fetch index (ring slots below it may be reused). The executor runs one
// descriptor at a time, in ring order (so FL_FENCE holds trivially):
//   OP_NOP          completion record only
//   OP_DMA_H2D_DDR  host [act, act + 72(c0+c1)) -> H2D landing ring -> 256->576 gearbox ->
//                   Ch0 words [a0, a0+c0) then Ch1 [a1, a1+c1); done when every DDR write is
//                   accepted by its EMIF (d_wr_done)
//   OP_DMA_D2H_DDR  Ch0 / Ch1 reads -> 576->256 gearbox -> D2H packer -> host out
//   OP_GEMM_* / OP_LM_HEAD_Q6K
//                   descriptor -> tf_core_link (with its activation beat count) and an H2D
//                   request for the activations straight into the core's act_wr port; result
//                   beats go to the D2H packer (row t at out + t * stride, merged when packed);
//                   the in-band DONE record closes the op
// then the 16-byte TfFpgaStatus through TXS (dwords 1..3, then seq_id last), unless FL_NO_STATUS,
// and the head write-back (RING_CTRL[1]).
// Shell-side checks (in addition to the core's): DDR ready / quiesce, DDR word ranges of DMA ops,
// host address alignment (H2D sources 32 B, D2H destinations / strides 4 B, status 16 B).

`default_nettype none

module tf_pcie_poll_ring #(
  parameter logic [31:0] CORE_CLK_HZ   = 32'd200_000_000,
  parameter logic [31:0] ACT_BUF_BYTES = 32'd307_200,      // 4 banks x 512 lines x 150 B
  parameter int          PORT_INDEX    = 0
) (
  input  wire logic          clk,
  input  wire logic          rst,            // PCIe application reset (registers, DMA engine)
  input  wire logic          dp_rst,         // datapath reset (core link / DDR ports), PCIe domain
  // ---- BAR0 (Avalon-MM slave behind the regs bridge, byte addresses 0x0000..0x7FFF) ----
  input  wire logic [14:0]   av_address,
  input  wire logic          av_read,
  input  wire logic          av_write,
  input  wire logic [31:0]   av_writedata,
  output logic [31:0]        av_readdata,
  output logic               av_readdatavalid,
  // ---- status inputs (already in this clock domain) ----
  input  wire logic [31:0]   temp_word,
  input  wire logic [3:0]    ddr_cal,        // {ch1 fail, ch0 fail, ch1 pass, ch0 pass}
  input  wire logic [63:0]   now,            // matrix-core cycle counter snapshot
  input  wire logic [31:0]   ddr_rd_ch0,
  input  wire logic [31:0]   ddr_rd_ch1,
  // ---- core link (PCIe side) ----
  output logic               ds_valid,
  input  wire logic          ds_ready,
  output logic [511:0]       ds_desc,
  output logic [31:0]        ds_act_beats,
  output logic               a_valid,
  input  wire logic          a_ready,
  output logic [255:0]       a_data,
  input  wire logic          o_valid,
  output logic               o_ready,
  input  wire logic [255:0]  o_data,
  input  wire logic [3:0]    o_nw,
  input  wire logic          o_last,
  input  wire logic          o_done,
  // ---- DDR DMA ports (PCIe side of tf_ddr_port), [0] = Ch0 (emif_top), [1] = Ch1 (emif_bot) ----
  output logic [1:0]         dd_valid,
  input  wire logic [1:0]    dd_ready,
  output logic               dd_write,
  output logic [24:0]        dd_addr [2],
  output logic [575:0]       dd_wdata,
  input  wire logic [1:0]    dr_valid,
  output logic [1:0]         dr_ready,
  input  wire logic [575:0]  dr_data [2],
  input  wire logic [31:0]   dd_wr_done [2],
  // ---- hard IP ----
  output logic               rd_desc_valid,
  output logic [159:0]       rd_desc_data,
  input  wire logic          rd_desc_ready,
  input  wire logic          rd_st_valid,
  input  wire logic [31:0]   rd_st_data,
  input  wire logic [63:0]   rdm_address,
  input  wire logic          rdm_write,
  input  wire logic [255:0]  rdm_writedata,
  input  wire logic [31:0]   rdm_byteenable,
  input  wire logic [4:0]    rdm_burstcount,
  output logic               rdm_waitrequest,
  output logic               wr_desc_valid,
  output logic [159:0]       wr_desc_data,
  input  wire logic          wr_desc_ready,
  input  wire logic          wr_st_valid,
  input  wire logic [31:0]   wr_st_data,
  input  wire logic [63:0]   wrm_address,
  input  wire logic          wrm_read,
  input  wire logic [4:0]    wrm_burstcount,
  output logic               wrm_waitrequest,
  output logic [255:0]       wrm_readdata,
  output logic               wrm_readdatavalid,
  output logic [63:0]        txs_address,
  output logic               txs_chipselect,
  output logic               txs_write,
  output logic [31:0]        txs_writedata,
  output logic [3:0]         txs_byteenable,
  output logic [4:0]         txs_burstcount,
  output logic               txs_read,
  input  wire logic          txs_waitrequest,
  // ---- LEDs ----
  output logic               led_ring_en,
  output logic               led_busy,
  output logic               led_error
);
  import tf_abi_pkg::*;

  localparam logic [1:0] TAG_DESC = 2'd0, TAG_ACT = 2'd1, TAG_DDRW = 2'd2;

  // ===========================================================================================
  // DMA engine
  // ===========================================================================================
  logic          tbl_we;
  logic [5:0]    tbl_idx;
  logic [63:0]   tbl_data;
  logic          h2d_req_valid, h2d_req_ready;
  logic [63:0]   h2d_req_addr;
  logic [31:0]   h2d_req_beats;
  logic          h2d_out_valid, h2d_out_ready, h2d_out_last, h2d_out_err, h2d_idle;
  logic [255:0]  h2d_out_data;
  logic          d2h_req_valid, d2h_req_ready;
  logic [63:0]   d2h_req_addr;
  logic [31:0]   d2h_req_row_dw, d2h_req_stride;
  logic [15:0]   d2h_req_rows;
  logic          d2h_in_valid, d2h_in_ready, d2h_in_last, d2h_idle;
  logic [255:0]  d2h_in_data;
  logic [3:0]    d2h_in_nw;
  logic          rec_valid, rec_ready, txs_idle;
  logic [63:0]   rec_addr;
  logic [2:0]    rec_ndw;
  logic [127:0]  rec_data;
  logic [31:0]   st_h2d_desc, st_d2h_desc;

  tf_pcie_dma_engine u_dma (
    .clk(clk), .rst(rst),
    .tbl_we(tbl_we), .tbl_idx(tbl_idx), .tbl_data(tbl_data),
    .h2d_req_valid(h2d_req_valid), .h2d_req_ready(h2d_req_ready), .h2d_req_addr(h2d_req_addr),
    .h2d_req_beats(h2d_req_beats), .h2d_out_valid(h2d_out_valid), .h2d_out_ready(h2d_out_ready),
    .h2d_out_data(h2d_out_data), .h2d_out_last(h2d_out_last), .h2d_out_err(h2d_out_err), .h2d_idle(h2d_idle),
    .d2h_req_valid(d2h_req_valid), .d2h_req_ready(d2h_req_ready), .d2h_req_addr(d2h_req_addr),
    .d2h_req_row_dw(d2h_req_row_dw), .d2h_req_stride(d2h_req_stride), .d2h_req_rows(d2h_req_rows),
    .d2h_in_valid(d2h_in_valid), .d2h_in_ready(d2h_in_ready), .d2h_in_data(d2h_in_data), .d2h_in_nw(d2h_in_nw),
    .d2h_in_last(d2h_in_last), .d2h_idle(d2h_idle),
    .rec_valid(rec_valid), .rec_ready(rec_ready), .rec_addr(rec_addr), .rec_ndw(rec_ndw), .rec_data(rec_data),
    .txs_idle(txs_idle), .st_h2d_desc(st_h2d_desc), .st_d2h_desc(st_d2h_desc),
    .rd_desc_valid(rd_desc_valid), .rd_desc_data(rd_desc_data), .rd_desc_ready(rd_desc_ready),
    .rd_st_valid(rd_st_valid), .rd_st_data(rd_st_data),
    .rdm_address(rdm_address), .rdm_write(rdm_write), .rdm_writedata(rdm_writedata),
    .rdm_byteenable(rdm_byteenable), .rdm_burstcount(rdm_burstcount), .rdm_waitrequest(rdm_waitrequest),
    .wr_desc_valid(wr_desc_valid), .wr_desc_data(wr_desc_data), .wr_desc_ready(wr_desc_ready),
    .wr_st_valid(wr_st_valid), .wr_st_data(wr_st_data),
    .wrm_address(wrm_address), .wrm_read(wrm_read), .wrm_burstcount(wrm_burstcount),
    .wrm_waitrequest(wrm_waitrequest), .wrm_readdata(wrm_readdata), .wrm_readdatavalid(wrm_readdatavalid),
    .txs_address(txs_address), .txs_chipselect(txs_chipselect), .txs_write(txs_write),
    .txs_writedata(txs_writedata), .txs_byteenable(txs_byteenable), .txs_burstcount(txs_burstcount),
    .txs_read(txs_read), .txs_waitrequest(txs_waitrequest)
  );

  // ===========================================================================================
  // registers
  // ===========================================================================================
  logic [31:0] scratch;
  logic [63:0] ring_base, head_wb, map_hash;
  logic [3:0]  ring_log2;
  logic [1:0]  ring_ctrl;
  logic [15:0] tail, fetch_idx;
  logic [31:0] err_flags, err_seq;
  logic        err_seq_v;
  logic [31:0] desc_done, busy_cycles;
  logic        quiesce_req;
  logic        abort_mode, ring_halt;
  logic [31:0] tbl_lo;
  logic [31:0] time_hi_l;
  logic [63:0] last_core_cyc;
  logic [31:0] last_err;

  wire  [15:0] ring_size = 16'd1 << ring_log2;
  wire  [15:0] ring_mask = ring_size - 16'd1;
  wire  [15:0] pend      = (tail - fetch_idx) & ring_mask;

  // executor / prefetch status (defined below)
  logic        ex_idle, pf_busy, df_empty, ddr_op_active;
  // DOORBELL RESET: tail <= 0 at once; fetching and execution stop; the reset completes (queued
  // descriptors dropped, head <= 0, errors / halt / abort cleared) as soon as no descriptor is in
  // flight and no prefetch is outstanding - also after a fetch-error halt or with descriptors
  // still queued (host close() mid-batch).
  logic        rst_pend, rst_do;
  wire         ring_idle = (pend == 16'd0) && df_empty && !pf_busy && ex_idle && !rst_pend;
  wire         ddr_ok    = !dp_rst && ddr_cal[0] && ddr_cal[1] && !ddr_cal[2] && !ddr_cal[3];
  wire         quiesced  = quiesce_req && !ddr_op_active;
  logic [31:0] status_w;                        // registered (BAR0 read timing)
  always_ff @(posedge clk) status_w <= {26'd0, quiesced, ddr_ok, (err_flags != 32'd0), ring_idle, !ring_idle, ring_ctrl[0]};

  // completion bookkeeping (from the executor)
  logic        cmpl_v;
  logic [31:0] cmpl_err, cmpl_seq, cmpl_cyc;
  logic        db_reset, fetch_err_v;

  // ---- writes (registered once before the decode: WP-2.2b timing; a read issued right after a
  // write still sees it, reads take 2 cycles) ----
  wire [12:0] wa = av_address[14:2];
  logic        w_v;
  logic [14:0] w_a;
  logic [31:0] w_d;
  always_ff @(posedge clk) begin
    w_v <= av_write;
    w_a <= av_address[14:0];
    w_d <= av_writedata;
    if (rst) w_v <= 1'b0;
  end
  logic [31:0] err_flags_nx;
  always_comb begin
    err_flags_nx = err_flags;
    if (w_v && {w_a[14:2], 2'b00} == 15'h0088) err_flags_nx = err_flags_nx & ~w_d;
    if (cmpl_v) err_flags_nx = err_flags_nx | cmpl_err;
    if (fetch_err_v) err_flags_nx = err_flags_nx | (32'd1 << TF_ERR_PCIE_READ) | (32'd1 << TF_ERR_ANY);
    if (rst_do) err_flags_nx = 32'd0;
  end
  always_ff @(posedge clk) begin
    tbl_we   <= 1'b0;
    db_reset <= 1'b0;
    if (w_v) begin
      if (w_a[14:9] == 6'b001000) begin                 // 0x1000 + 8i, i < 64
        if (!w_a[2]) tbl_lo <= w_d;
        else begin
          tbl_we   <= 1'b1;
          tbl_idx  <= w_a[8:3];
          tbl_data <= {w_d, tbl_lo};
        end
      end else begin
        case ({w_a[14:2], 2'b00})
          15'h0010: scratch <= w_d;
          15'h0080: begin
            case (w_d[31:28])
              TF_DB_TAIL:  tail <= w_d[15:0] & ring_mask;
              TF_DB_RESET: db_reset <= 1'b1;
              TF_DB_ABORT: abort_mode <= 1'b1;
              default: ;
            endcase
          end
          15'h0090: ring_base[31:0]  <= w_d;
          15'h0094: ring_base[63:32] <= w_d;
          15'h0098: ring_log2 <= (w_d[3:0] < 4'd4) ? 4'd4 : (w_d[3:0] > 4'd12 || w_d[31:4] != 28'd0) ? 4'd12 : w_d[3:0];
          15'h009C: ring_ctrl <= w_d[1:0];
          15'h00A8: head_wb[31:0]  <= w_d;
          15'h00AC: head_wb[63:32] <= w_d;
          15'h0204: quiesce_req <= w_d[0];
          15'h0250: map_hash[31:0]  <= w_d;
          15'h0254: map_hash[63:32] <= w_d;
          default: ;
        endcase
      end
    end
    // sticky error union (RW1C) and first failing sequence number
    err_flags <= err_flags_nx;
    if (cmpl_v && cmpl_err != 32'd0 && !err_seq_v) begin
      err_seq   <= cmpl_seq;
      err_seq_v <= 1'b1;
    end
    if (err_flags == 32'd0 && !(cmpl_v && cmpl_err != 32'd0)) err_seq_v <= 1'b0;
    if (cmpl_v) begin
      desc_done   <= desc_done + 32'd1;
      busy_cycles <= busy_cycles + cmpl_cyc;
      last_err    <= cmpl_err;
    end
    if (db_reset) tail <= 16'd0;
    if (rst_do) begin
      err_seq_v  <= 1'b0;
      abort_mode <= 1'b0;
    end
    if (abort_mode && ring_idle) abort_mode <= 1'b0;
    if (rst) begin
      scratch     <= 32'd0;
      ring_base   <= 64'd0;
      ring_log2   <= 4'd4;
      ring_ctrl   <= 2'd0;
      head_wb     <= 64'd0;
      map_hash    <= 64'd0;
      tail        <= 16'd0;
      err_flags   <= 32'd0;
      err_seq     <= 32'd0;
      err_seq_v   <= 1'b0;
      desc_done   <= 32'd0;
      busy_cycles <= 32'd0;
      quiesce_req <= 1'b0;
      abort_mode  <= 1'b0;
      last_err    <= 32'd0;
      tbl_we      <= 1'b0;
      db_reset    <= 1'b0;
    end
  end

  // ---- reads: address latched, then a registered mux (readdatavalid 2 cycles after read) ----
  logic        rd_v1;
  logic [12:0] rd_a1;
  always_ff @(posedge clk) begin
    rd_v1 <= av_read;
    rd_a1 <= wa;
    av_readdatavalid <= rd_v1;
    if (rd_v1) begin
      av_readdata <= 32'd0;
      case ({rd_a1, 2'b00})
        15'h0000: av_readdata <= TF_SHELL_ID;
        15'h0004: av_readdata <= TF_CAPS;
        15'h0008: av_readdata <= TF_CAPS2;
        15'h000C: av_readdata <= 32'(PORT_INDEX);
        15'h0010: av_readdata <= scratch;
        15'h0030: av_readdata <= now[31:0];
        15'h0040: av_readdata <= TF_PCIE_ID;
        15'h0050: av_readdata <= temp_word;
        15'h0060: av_readdata <= TF_ABI_VERSION;
        15'h0064: av_readdata <= CORE_CLK_HZ;
        15'h0068: av_readdata <= ACT_BUF_BYTES;
        15'h006C: av_readdata <= 32'(TF_CHUNK_SHIFT_BITS);
        15'h0070: av_readdata <= 32'(TF_CHUNK_COUNT_MAX);
        15'h0074: begin
          av_readdata <= now[31:0];
          time_hi_l   <= now[63:32];
        end
        15'h0078: av_readdata <= time_hi_l;
        15'h0084: av_readdata <= status_w;
        15'h0088: av_readdata <= err_flags;
        15'h008C: av_readdata <= err_seq;
        15'h0090: av_readdata <= ring_base[31:0];
        15'h0094: av_readdata <= ring_base[63:32];
        15'h0098: av_readdata <= {28'd0, ring_log2};
        15'h009C: av_readdata <= {30'd0, ring_ctrl};
        15'h00A0: av_readdata <= {16'd0, fetch_idx};
        15'h00A4: av_readdata <= {16'd0, tail};
        15'h00A8: av_readdata <= head_wb[31:0];
        15'h00AC: av_readdata <= head_wb[63:32];
        15'h00B0: av_readdata <= desc_done;
        15'h00B4: av_readdata <= busy_cycles;
        15'h00B8: av_readdata <= ddr_rd_ch0;
        15'h00BC: av_readdata <= ddr_rd_ch1;
        // WP-2.2b bring-up / debug (not part of the frozen ABI; unused offsets)
        15'h00C0: av_readdata <= st_h2d_desc;
        15'h00C4: av_readdata <= st_d2h_desc;
        15'h00C8: av_readdata <= last_core_cyc[31:0];
        15'h00CC: av_readdata <= last_err;
        15'h00D0: av_readdata <= {abort_mode, ring_halt, pf_busy, df_empty, h2d_idle, d2h_idle, txs_idle, dp_rst, rst_pend, 23'd0};
        15'h0200: av_readdata <= {23'd0, 1'b1, 4'd0, ddr_cal};
        15'h0204: av_readdata <= {30'd0, quiesced, quiesce_req};
        15'h021C: av_readdata <= TF_DDR_INFO_VALUE;
        15'h0240: av_readdata <= 32'(TF_DDR_WORDS_PER_CH);
        15'h0244: av_readdata <= 32'(TF_DDR_WORD_BYTES);
        15'h0248: av_readdata <= 32'(TF_DDR_USER_CLK_HZ);
        15'h0250: av_readdata <= map_hash[31:0];
        15'h0254: av_readdata <= map_hash[63:32];
        default: ;
      endcase
    end
    if (rst) begin
      rd_v1 <= 1'b0;
      av_readdatavalid <= 1'b0;
    end
  end

  // ===========================================================================================
  // H2D request arbitration (executor first) and beat routing by request tag
  // ===========================================================================================
  logic        x_h2d_v, x_h2d_ack;
  logic [63:0] x_h2d_addr;
  logic [31:0] x_h2d_beats;
  logic [1:0]  x_h2d_tag;
  logic        pf_v, pf_ack;
  logic [63:0] pf_addr;
  logic [31:0] pf_beats;
  logic [1:0]  tg_dout;
  logic        tg_empty, tg_full;
  logic [4:0]  tg_cnt;
  assign h2d_req_valid = (x_h2d_v || pf_v) && (tg_cnt < 5'd14);
  assign h2d_req_addr  = x_h2d_v ? x_h2d_addr : pf_addr;
  assign h2d_req_beats = x_h2d_v ? x_h2d_beats : pf_beats;
  wire   h2d_acc   = h2d_req_valid && h2d_req_ready;
  assign x_h2d_ack = h2d_acc && x_h2d_v;
  assign pf_ack    = h2d_acc && !x_h2d_v;
  wire   beat      = h2d_out_valid && h2d_out_ready;
  tf_sfifo #(.W(2), .D(16)) u_tag (
    .clk(clk), .rst(rst), .push(h2d_acc), .din(x_h2d_v ? x_h2d_tag : TAG_DESC),
    .pop(beat && h2d_out_last), .dout(tg_dout), .empty(tg_empty), .full(tg_full), .count(tg_cnt)
  );

  logic          gb1_in_ready;
  always_comb begin
    h2d_out_ready = 1'b0;
    if (!tg_empty) begin
      case (tg_dout)
        TAG_DESC: h2d_out_ready = 1'b1;               // descriptor FIFO space was reserved
        TAG_ACT:  h2d_out_ready = a_ready;
        default:  h2d_out_ready = gb1_in_ready;
      endcase
    end
  end
  assign a_valid = h2d_out_valid && !tg_empty && (tg_dout == TAG_ACT);
  assign a_data  = h2d_out_data;

  // descriptor assembly -> descriptor FIFO
  logic         dh_half, dh_err;
  logic [255:0] dh_lo;
  logic         df_push, df_pop;
  logic [512:0] df_din, df_dout;
  logic [3:0]   df_cnt;
  always_ff @(posedge clk) begin
    df_push <= 1'b0;
    if (beat && tg_dout == TAG_DESC) begin
      if (!dh_half) begin
        dh_lo   <= h2d_out_data;
        dh_err  <= h2d_out_err;
        dh_half <= 1'b1;
      end else begin
        df_push <= 1'b1;
        df_din  <= {dh_err | h2d_out_err, h2d_out_data, dh_lo};
        dh_half <= 1'b0;
      end
    end
    if (rst) begin
      dh_half <= 1'b0;
      df_push <= 1'b0;
    end
  end
  tf_sfifo #(.W(513), .D(8)) u_df (
    .clk(clk), .rst(rst || rst_do), .push(df_push), .din(df_din), .pop(df_pop), .dout(df_dout),
    .empty(df_empty), .full(), .count(df_cnt)
  );

  // prefetcher: one request (<= 8 descriptors, contiguous, fits the FIFO) in flight
  logic [3:0]  pf_left;
  wire  [15:0] contig = ring_size - fetch_idx;
  // sizing is registered (one cycle stale): fetch_idx only moves on pf_ack, after which pf_busy
  // blocks the next request until every descriptor is in the FIFO; the push still in the
  // assembly register is counted, and tail / df_cnt only move in the safe direction meanwhile
  // (WP-2.2b timing: pend / contig are registered first, so they are two cycles stale - still
  // far inside the pf_busy window; pf_ok stays low for two cycles after a reset)
  logic [15:0] pf_n;
  logic        pf_ok;                          // pf_n was computed outside a reset
  logic        pf_ok_p;
  logic [15:0] pend_q, contig_q;
  wire  [3:0]  df_used = df_cnt + (df_push ? 4'd1 : 4'd0);
  always_ff @(posedge clk) begin
    logic [15:0] n;
    pend_q   <= pend;
    contig_q <= contig;
    n = pend_q;
    if (n > contig_q) n = contig_q;
    if (n > 16'(4'd8 - df_used)) n = 16'(4'd8 - df_used);
    pf_n    <= n;
    pf_ok_p <= !(db_reset || rst_pend || rst_do);
    pf_ok   <= pf_ok_p && !(db_reset || rst_pend || rst_do);
    pf_addr <= ring_base + {42'd0, fetch_idx, 6'd0};
    if (rst) begin
      pf_n    <= 16'd0;
      pf_ok   <= 1'b0;
      pf_ok_p <= 1'b0;
    end
  end
  assign pf_v     = ring_ctrl[0] && !ring_halt && !pf_busy && pf_ok && (pf_n != 16'd0) && !db_reset && !rst_pend;
  assign pf_beats = {pf_n[14:0], 1'b0};
  assign pf_busy  = (pf_left != 4'd0);
  always_ff @(posedge clk) begin
    if (pf_ack) begin
      fetch_idx <= (fetch_idx + pf_n) & ring_mask;
      pf_left   <= 4'(pf_n);
    end else if (df_push && pf_left != 4'd0) begin
      pf_left <= pf_left - 4'd1;
    end
    if (rst_do) fetch_idx <= 16'd0;
    if (rst) begin
      fetch_idx <= 16'd0;
      pf_left   <= 4'd0;
    end
  end

  // ===========================================================================================
  // H2D DDR path: gearbox -> word sink (Ch0 words first, then Ch1)
  // ===========================================================================================
  logic          gb1_start, gb1_out_valid, gb1_out_ready, gb1_busy;
  logic [31:0]   gb1_words;
  logic [575:0]  gb1_word;
  tf_gb_256to576 u_gb1 (
    .clk(clk), .rst(rst || dp_rst), .start(gb1_start), .words(gb1_words),
    .in_valid(h2d_out_valid && !tg_empty && tg_dout == TAG_DDRW), .in_ready(gb1_in_ready),
    .in_data(h2d_out_data), .in_last(h2d_out_last),
    .out_valid(gb1_out_valid), .out_ready(gb1_out_ready), .out_word(gb1_word), .busy(gb1_busy)
  );

  // D2H DDR path: read issuers + gearbox (Ch0 words first, then Ch1)
  logic          gb2_start, gb2_in_valid, gb2_in_ready, gb2_out_valid, gb2_out_ready, gb2_last, gb2_busy;
  logic [575:0]  gb2_in_word;
  logic [255:0]  gb2_data;
  logic [3:0]    gb2_nw;
  tf_gb_576to256 u_gb2 (
    .clk(clk), .rst(rst || dp_rst), .start(gb2_start), .words(gb1_words),
    .in_valid(gb2_in_valid), .in_ready(gb2_in_ready), .in_word(gb2_in_word),
    .out_valid(gb2_out_valid), .out_ready(gb2_out_ready), .out_data(gb2_data), .out_nw(gb2_nw),
    .out_last(gb2_last), .busy(gb2_busy)
  );

  // ===========================================================================================
  // executor
  // ===========================================================================================
  typedef enum logic [4:0] {
    E_IDLE, E_DEC, E_DEC2, E_DEC3, E_DISP,
    E_H2DD, E_H2DD_RUN,
    E_D2HD, E_D2HD_RUN,
    E_CORE, E_CORE_RUN, E_CORE_FIN,
    E_STAT, E_REC, E_HWB
  } ex_e;
  ex_e           ex;
  tf_fpga_desc_t d;
  logic          d_ferr;
  logic [63:0]   t0;
  logic [63:0]   cyc64;
  // decoded
  logic          k_nop, k_h2dd, k_d2hd, k_core, k_lmh, k_topk, k_fused, k_nostat;
  logic [31:0]   e_pre;                     // shell-detected errors
  logic          st_ok;                     // status address usable
  logic [31:0]   act_rb;                    // activation row bytes (core formula)
  logic          act_ok;
  logic [31:0]   act_beats;
  logic [25:0]   w_tot;                     // c0 + c1 words
  logic [31:0]   row_dw, row_bytes, stride, o_dw;
  logic [24:0]   pa_lo, po_lo;              // B * x[17:0]   (x = act_rb, row_dw; WP-2.2b timing:
  logic [20:0]   pa_hi, po_hi;              // B * x[31:18]   7 x 32 products in 2 steps)
  logic [31:0]   o_prod;                    // B * row_dw (mod 2^32)
  logic [15:0]   o_rows;
  // run state
  logic [31:0]   err_run;                   // errors raised while executing
  logic [31:0]   core_err;
  logic          x_act_pend;                // activation request still to be issued
  logic [31:0]   x_act_left;                // activation beats still to be routed
  logic          ds_sent, d2h_sent, x_ddrw_pend;
  logic [25:0]   l0;                        // words still going to Ch0 (H2D) / coming from Ch0 (D2H)
  logic [24:0]   wa0, wa1;                  // next word address per channel
  logic [25:0]   r0_left, r1_left;          // D2H read commands still to issue
  logic [31:0]   wbase0, wbase1;
  logic [31:0]   h2dd_beats, d2hd_dw;           // ceil(72 W / 32), 18 W (W = c0 + c1)

  assign ex_idle = (ex == E_IDLE);
  assign ddr_op_active = (ex == E_H2DD) || (ex == E_H2DD_RUN) || (ex == E_D2HD) || (ex == E_D2HD_RUN) ||
                         (ex == E_CORE) || (ex == E_CORE_RUN) || (ex == E_CORE_FIN);
  assign df_pop = (ex == E_IDLE) && !df_empty && ring_ctrl[0] && !rst_pend && !db_reset;
  assign led_ring_en = ring_ctrl[0];
  assign led_busy    = !ring_idle;
  assign led_error   = (err_flags != 32'd0);

  // ---- core link ----
  assign ds_valid     = (ex == E_CORE) && !ds_sent;
  assign ds_desc      = d;
  assign ds_act_beats = act_beats;

  // ---- H2D requests of the executor ----
  assign x_h2d_v     = ((ex == E_CORE) && x_act_pend) || ((ex == E_H2DD) && x_ddrw_pend);
  assign x_h2d_addr  = d.host_act_bus_addr;
  assign x_h2d_beats = (ex == E_CORE) ? act_beats : h2dd_beats;
  assign x_h2d_tag   = (ex == E_CORE) ? TAG_ACT : TAG_DDRW;

  // ---- DDR command mux ----
  wire  wsel = (l0 == 26'd0);                // H2D word sink: 0 -> Ch0, 1 -> Ch1
  always_comb begin
    dd_valid = 2'b00;
    dd_write = 1'b0;
    dd_addr[0] = wa0;
    dd_addr[1] = wa1;
    dd_wdata = gb1_word;
    gb1_out_ready = 1'b0;
    if (ex == E_H2DD_RUN) begin
      dd_write = 1'b1;
      dd_valid[wsel] = gb1_out_valid;
      gb1_out_ready  = dd_ready[wsel];
    end else if (ex == E_D2HD_RUN) begin
      dd_valid[0] = (r0_left != 26'd0);
      dd_valid[1] = (r1_left != 26'd0);
    end
  end
  // D2H DDR gearbox input: Ch0 return words first
  assign gb2_in_valid = (ex == E_D2HD_RUN) && ((l0 != 26'd0) ? dr_valid[0] : dr_valid[1]);
  assign gb2_in_word  = (l0 != 26'd0) ? dr_data[0] : dr_data[1];
  assign dr_ready[0]  = (ex == E_D2HD_RUN) && (l0 != 26'd0) && gb2_in_ready;
  assign dr_ready[1]  = (ex == E_D2HD_RUN) && (l0 == 26'd0) && gb2_in_ready;

  // ---- D2H request + stream source ----
  assign d2h_req_valid  = ((ex == E_D2HD) || (ex == E_CORE_RUN && o_valid && !o_done)) && !d2h_sent;
  assign d2h_req_addr   = d.host_out_bus_addr;
  assign d2h_req_row_dw = (ex == E_D2HD) ? d2hd_dw : o_dw;
  assign d2h_req_stride = (ex == E_D2HD) ? 32'd0 : stride;
  assign d2h_req_rows   = (ex == E_D2HD) ? 16'd1 : o_rows;
  always_comb begin
    d2h_in_valid  = 1'b0;
    d2h_in_data   = o_data;
    d2h_in_nw     = o_nw;
    d2h_in_last   = o_last;
    o_ready       = 1'b0;
    gb2_out_ready = 1'b0;
    if (ex == E_CORE_RUN) begin
      d2h_in_valid = o_valid && !o_done && d2h_sent;
      o_ready      = o_valid && (o_done || (d2h_sent && d2h_in_ready));
    end else if (ex == E_D2HD_RUN) begin
      d2h_in_valid  = gb2_out_valid;
      d2h_in_data   = gb2_data;
      d2h_in_nw     = gb2_nw;
      d2h_in_last   = gb2_last;
      gb2_out_ready = d2h_in_ready;
    end
  end

  // ---- TXS records ----
  assign rec_valid = (ex == E_REC) || (ex == E_HWB && ring_ctrl[1]);
  assign rec_addr  = (ex == E_REC) ? d.host_status_bus_addr : head_wb;
  assign rec_ndw   = (ex == E_REC) ? 3'd4 : 3'd1;
  assign rec_data  = (ex == E_REC) ? {cmpl_err, cyc64[63:32], cyc64[31:0], d.seq_id} : {96'd0, 16'd0, fetch_idx};

  // decode helpers (combinational on the latched descriptor)
  wire [7:0]  op   = d.op;
  wire [15:0] K16  = d.cols_k[15:0];
  wire [24:0] R25  = d.rows_per_ch[24:0];
  wire [5:0]  kk   = d.aux16[5:0];
  function automatic logic chk_range(input logic [31:0] a, input logic [31:0] c);
    return (a[31:25] == 7'd0) && (c[31:25] == 7'd0) && ((26'(a[24:0]) + 26'(c[24:0])) <= 26'(TF_DDR_WORDS_PER_CH));
  endfunction


  wire  [63:0] cyc_now = now - t0;
  always_ff @(posedge clk) begin
    cmpl_v      <= 1'b0;
    fetch_err_v <= 1'b0;
    gb1_start   <= 1'b0;
    gb2_start   <= 1'b0;
    if (beat && tg_dout == TAG_ACT && x_act_left != 32'd0) x_act_left <= x_act_left - 32'd1;
    if (beat && tg_dout != TAG_DESC && h2d_out_err) err_run[TF_ERR_PCIE_READ] <= 1'b1;
    if (x_h2d_ack) begin
      x_act_pend  <= 1'b0;
      x_ddrw_pend <= 1'b0;
    end
    if (ds_valid && ds_ready) ds_sent <= 1'b1;
    if (d2h_req_valid && d2h_req_ready) d2h_sent <= 1'b1;

    case (ex)
      E_IDLE: if (df_pop) begin
        d      <= tf_fpga_desc_t'(df_dout[511:0]);
        d_ferr <= df_dout[512];
        t0     <= now;
        ex     <= E_DEC;
      end
      E_DEC: begin
        k_nop    <= (op == TF_OP_NOP);
        k_h2dd   <= (op == TF_OP_DMA_H2D_DDR);
        k_d2hd   <= (op == TF_OP_DMA_D2H_DDR);
        k_core   <= (op >= TF_OP_GEMM_PTQ1) && (op <= TF_OP_LM_HEAD_Q6K);
        k_lmh    <= (op == TF_OP_LM_HEAD_Q6K);
        k_topk   <= (op == TF_OP_LM_HEAD_Q6K) && d.flags[TF_FL_TOPK];
        k_fused  <= (op == TF_OP_GEMM_PTQ1) && d.flags[TF_FL_FUSED_FFN];
        k_nostat <= d.flags[TF_FL_NO_STATUS];
        st_ok    <= (d.host_status_bus_addr[3:0] == 4'd0);
        // activation row bytes: the core's exact formula per wire format
        case (d.act_fmt)
          TF_ACT_F32:  act_rb <= 32'(K16) * 32'd4;
          TF_ACT_Q8_0: act_rb <= (32'(K16) * 32'd17) >> 4;
          TF_ACT_Q8_K: act_rb <= (32'(K16) * 32'd73) >> 6;
          default:     act_rb <= 32'(K16) * 32'd2;
        endcase
        act_ok <= (d.act_fmt <= TF_ACT_BF16) && (d.batch_b != 16'd0) && (d.batch_b <= 16'(TF_MAX_BATCH)) &&
                  (d.cols_k != 32'd0) && (d.cols_k <= 32'd8192);
        w_tot  <= 26'(d.ch0_word_count[24:0]) + 26'(d.ch1_word_count[24:0]);
        row_dw <= (op == TF_OP_LM_HEAD_Q6K && d.flags[TF_FL_TOPK]) ? {25'd0, kk, 1'b0}
                : (op == TF_OP_GEMM_PTQ1 && d.flags[TF_FL_FUSED_FFN]) ? 32'd2048 : {6'd0, R25, 1'b0};
        err_run  <= 32'd0;
        core_err <= 32'd0;
        ds_sent  <= 1'b0;
        d2h_sent <= 1'b0;
        ex       <= E_DEC2;
      end
      E_DEC2: begin
        act_ok    <= act_ok && (act_rb[4:0] == 5'd0);
        pa_lo     <= 25'(d.batch_b[6:0]) * 25'(act_rb[17:0]);
        pa_hi     <= 21'(d.batch_b[6:0]) * 21'(act_rb[31:18]);
        po_lo     <= 25'(d.batch_b[6:0]) * 25'(row_dw[17:0]);
        po_hi     <= 21'(d.batch_b[6:0]) * 21'(row_dw[31:18]);
        row_bytes <= {row_dw[29:0], 2'b00};
        stride    <= (!k_lmh && d.aux32 != 32'd0) ? d.aux32 : {row_dw[29:0], 2'b00};
        e_pre     <= 32'd0;
        if (abort_mode) e_pre[TF_ERR_ABORTED] <= 1'b1;
        else begin
          if (!(k_nop || k_h2dd || k_d2hd || k_core)) e_pre[TF_ERR_BAD_OP] <= 1'b1;
          if ((k_h2dd || k_d2hd || k_core) && quiesce_req) e_pre[TF_ERR_QUIESCED] <= 1'b1;
          if ((k_h2dd || k_d2hd || k_core) && !ddr_ok) e_pre[TF_ERR_DDR_NOT_READY] <= 1'b1;
          if ((k_h2dd || k_d2hd) && !(chk_range(d.ch0_word_addr, d.ch0_word_count) && chk_range(d.ch1_word_addr, d.ch1_word_count)))
            e_pre[TF_ERR_BAD_ADDR] <= 1'b1;
          if (k_h2dd && d.host_act_bus_addr[4:0] != 5'd0) e_pre[TF_ERR_BAD_ADDR] <= 1'b1;
          if (k_d2hd && d.host_out_bus_addr[1:0] != 2'd0) e_pre[TF_ERR_BAD_ADDR] <= 1'b1;
          if (k_core && (d.host_act_bus_addr[4:0] != 5'd0 || d.host_out_bus_addr[1:0] != 2'd0 ||
                         (!k_lmh && d.aux32[1:0] != 2'd0))) e_pre[TF_ERR_BAD_ADDR] <= 1'b1;
          if (!st_ok && !k_nostat) e_pre[TF_ERR_BAD_ADDR] <= 1'b1;
        end
        ex <= E_DEC3;
      end
      E_DEC3: begin
        act_beats <= act_ok ? ((32'(pa_lo) + {pa_hi[13:0], 18'd0}) >> 5) : 32'd0;   // (B * act_rb) >> 5
        o_prod    <= 32'(po_lo) + {po_hi[13:0], 18'd0};                             // B * row_dw
        ex        <= E_DISP;
      end
      E_DISP: begin
        // output geometry (core ops): packed rows merge into one row
        if (stride == row_bytes) begin
          o_rows <= 16'd1;
          o_dw   <= o_prod;
        end else begin
          o_rows <= {9'd0, d.batch_b[6:0]};
          o_dw   <= row_dw;
        end
        x_act_left <= act_beats;
        x_act_pend <= (act_beats != 32'd0);
        x_ddrw_pend <= 1'b1;
        l0     <= 26'(d.ch0_word_count[24:0]);
        wa0    <= d.ch0_word_addr[24:0];
        wa1    <= d.ch1_word_addr[24:0];
        r0_left <= 26'(d.ch0_word_count[24:0]);
        r1_left <= 26'(d.ch1_word_count[24:0]);
        wbase0 <= dd_wr_done[0];
        wbase1 <= dd_wr_done[1];
        gb1_words <= 32'(w_tot);
        h2dd_beats <= ({6'd0, w_tot} + {3'd0, w_tot, 3'd0} + 32'd3) >> 2;       // (9W + 3) / 4
        d2hd_dw    <= {2'd0, w_tot, 4'd0} + {5'd0, w_tot, 1'b0};                // 18 W
        if (d_ferr) begin
          // the descriptor itself could not be read: no status address to trust; halt the ring
          fetch_err_v <= 1'b1;
          ex <= E_IDLE;
        end else if (e_pre != 32'd0 || k_nop) ex <= E_STAT;
        else if (k_h2dd) begin
          if (w_tot == 26'd0) ex <= E_STAT;
          else begin
            gb1_start <= 1'b1;
            ex <= E_H2DD;
          end
        end else if (k_d2hd) begin
          if (w_tot == 26'd0) ex <= E_STAT;
          else begin
            gb2_start <= 1'b1;
            ex <= E_D2HD;
          end
        end else ex <= E_CORE;
      end
      // ---------------- OP_DMA_H2D_DDR ----------------
      E_H2DD: if (x_h2d_ack) ex <= E_H2DD_RUN;
      E_H2DD_RUN: begin
        if (gb1_out_valid && gb1_out_ready) begin
          if (!wsel) begin
            l0  <= l0 - 26'd1;
            wa0 <= wa0 + 25'd1;
          end else wa1 <= wa1 + 25'd1;
        end
        if (!gb1_busy && (dd_wr_done[0] - wbase0) == 32'(d.ch0_word_count[24:0])
                      && (dd_wr_done[1] - wbase1) == 32'(d.ch1_word_count[24:0])) ex <= E_STAT;
      end
      // ---------------- OP_DMA_D2H_DDR ----------------
      E_D2HD: if (d2h_sent || (d2h_req_valid && d2h_req_ready)) begin
        l0 <= 26'(d.ch0_word_count[24:0]);
        ex <= E_D2HD_RUN;
      end
      E_D2HD_RUN: begin
        if (dd_valid[0] && dd_ready[0]) begin
          r0_left <= r0_left - 26'd1;
          wa0     <= wa0 + 25'd1;
        end
        if (dd_valid[1] && dd_ready[1]) begin
          r1_left <= r1_left - 26'd1;
          wa1     <= wa1 + 25'd1;
        end
        if (dr_ready[0] && dr_valid[0]) l0 <= l0 - 26'd1;
        if (!gb2_busy && !gb2_start && d2h_idle) ex <= E_STAT;
      end
      // ---------------- GEMM / LM_HEAD ----------------
      E_CORE: if ((ds_sent || (ds_valid && ds_ready)) && !x_act_pend) ex <= E_CORE_RUN;
      E_CORE_RUN: if (o_valid && o_done && o_ready) begin
        core_err      <= o_data[63:32];
        last_core_cyc <= o_data[127:64];
        ex            <= E_CORE_FIN;
      end
      E_CORE_FIN: if (x_act_left == 32'd0 && (!d2h_sent || d2h_idle)) ex <= E_STAT;
      // ---------------- completion ----------------
      E_STAT: begin
        cyc64    <= cyc_now;
        cmpl_err <= ((e_pre | err_run | core_err) != 32'd0) ? (e_pre | err_run | core_err | (32'd1 << TF_ERR_ANY)) : 32'd0;
        cmpl_seq <= d.seq_id;
        cmpl_cyc <= cyc_now[31:0];
        cmpl_v   <= 1'b1;
        ex       <= (!k_nostat && st_ok) ? E_REC : E_HWB;
      end
      E_REC: if (rec_ready) ex <= E_HWB;
      E_HWB: if (!ring_ctrl[1] || rec_ready) ex <= E_IDLE;
      default: ex <= E_IDLE;
    endcase

    if (rst) begin
      ex          <= E_IDLE;
      cmpl_v      <= 1'b0;
      fetch_err_v <= 1'b0;
      ds_sent     <= 1'b0;
      d2h_sent    <= 1'b0;
      x_act_pend  <= 1'b0;
      x_ddrw_pend <= 1'b0;
      x_act_left  <= 32'd0;
      last_core_cyc <= 64'd0;
    end
  end

  // ring halt after a descriptor fetch error (cleared by DOORBELL RESET)
  always_ff @(posedge clk) begin
    if (fetch_err_v) ring_halt <= 1'b1;
    if (rst_do) ring_halt <= 1'b0;
    if (rst) ring_halt <= 1'b0;
  end
  // pending reset: completes when the executor is idle and no prefetch beat is outstanding
  assign rst_do = rst_pend && ex_idle && !pf_busy && !dh_half && !df_push;
  always_ff @(posedge clk) begin
    if (db_reset) rst_pend <= 1'b1;
    else if (rst_do) rst_pend <= 1'b0;
    if (rst) rst_pend <= 1'b0;
  end

`ifndef SYNTHESIS
  always_ff @(posedge clk) if (!rst) begin
    if (df_push && df_cnt == 4'd8) $error("%m: descriptor FIFO overflow");
    if (ex == E_CORE_RUN && o_valid && !o_done && !d2h_sent && d2h_req_valid && !d2h_req_ready && 1'b0) ;
  end
`endif
endmodule

`default_nettype wire
