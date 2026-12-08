// TritFabric WP-2.2a - dual-channel DDR4 burst-1 read streamer + dual-clock ring buffers.
//
// Per channel (Ch0 = rows [M/2, 3M/4), Ch1 = rows [3M/4, M); identical, never arbitrated):
//   * Avalon-MM read master in that channel's EMIF user clock (266.667 MHz, emif_usr_clk of the
//     Lab 05 ddr_port: addr[24:0], read, ready (= waitrequest_n), rdata[575:0], rvalid; burst 1).
//     One request per cycle while credits allow: up to MAX_OUTSTANDING reads in flight, and never
//     more words requested than the ring can hold (credit = RING_WORDS - (issued - released)), so
//     the non-back-pressurable read data can always be written.
//   * Read data is written in arrival order into a 4-bank dual-clock ring (RING_WORDS x 576 b,
//     M20K): word w -> bank w % 4, row (w / 4) % (RING_WORDS / 4).
//   * Core side (clk, 175 MHz): any 4 consecutive ring words per cycle (window read, latency 3),
//     so engines consume up to 4 words / core cycle - the 266.67 MHz x 576 b EMIF stream (19.2
//     GB/s peak per channel) is never throttled by the 200 MHz core.
//   * Free-running absolute word counters (never reset per op, so no multi-bit CDC jumps):
//     written count -> Gray -> 2-FF -> core `avail`; core `rel` (all words below are dead) ->
//     toggle-handshake bus CDC -> channel credit logic (stale = conservative).
//   * Address sequence per pass: base + k (contiguous) or, with seg_len != 0, segments of
//     seg_len words every seg_stride words (expert-slot gate / up bundles: 25 of every 50).
//     `passes` repeats the region (LM_HEAD token-tile passes).

`default_nettype none

module ddr_burst_streamer #(
  parameter int RING_WORDS      = 2048,
  parameter int MAX_OUTSTANDING = 64
) (
  // ---- core domain ----------------------------------------------------------------------
  input  wire logic          clk,
  input  wire logic          rst_n,
  input  wire logic          start,            // pulse: latch cfg_* and start both channels
  input  wire logic [24:0]   cfg_base   [2],
  input  wire logic [31:0]   cfg_words  [2],   // words per pass
  input  wire logic [15:0]   cfg_passes,
  input  wire logic [15:0]   cfg_seg_len,      // 0 = contiguous
  input  wire logic [15:0]   cfg_seg_stride,
  output logic [31:0]        avail      [2],   // words written into the ring (absolute)
  input  wire logic [31:0]   rel        [2],   // words released by the core (absolute)
  input  wire logic          win_req    [2],
  input  wire logic [31:0]   win_base   [2],   // absolute index of window word 0
  output logic               win_valid  [2],   // 3 cycles after win_req
  output logic [4*576-1:0]   win_data   [2],
  // ---- channel domains ------------------------------------------------------------------
  input  wire logic          ch_clk     [2],
  input  wire logic          ch_rst_n   [2],
  output logic [24:0]        ch_addr    [2],
  output logic               ch_read    [2],
  input  wire logic          ch_ready   [2],
  input  wire logic [575:0]  ch_rdata   [2],
  input  wire logic          ch_rvalid  [2],
  output logic [31:0]        ch_rd_words[2]    // perf: words received (channel domain)
);
  // start request: toggle in the core domain, synchronized per channel
  logic start_tg;
  always_ff @(posedge clk) begin
    if (start) start_tg <= ~start_tg;
    if (!rst_n) start_tg <= 1'b0;
  end

  for (genvar c = 0; c < 2; c++) begin : g_ch
    tf_ddr_chan_stream #(.RING_WORDS(RING_WORDS), .MAX_OUTSTANDING(MAX_OUTSTANDING)) u_ch (
      .clk(clk), .rst_n(rst_n), .start_tg(start_tg),
      .cfg_base(cfg_base[c]), .cfg_words(cfg_words[c]), .cfg_passes(cfg_passes),
      .cfg_seg_len(cfg_seg_len), .cfg_seg_stride(cfg_seg_stride),
      .avail(avail[c]), .rel(rel[c]),
      .win_req(win_req[c]), .win_base(win_base[c]), .win_valid(win_valid[c]), .win_data(win_data[c]),
      .ch_clk(ch_clk[c]), .ch_rst_n(ch_rst_n[c]), .ch_addr(ch_addr[c]), .ch_read(ch_read[c]),
      .ch_ready(ch_ready[c]), .ch_rdata(ch_rdata[c]), .ch_rvalid(ch_rvalid[c]), .ch_rd_words(ch_rd_words[c])
    );
  end
endmodule

// One channel: Avalon read master + ring + CDC.
module tf_ddr_chan_stream #(
  parameter int RING_WORDS      = 2048,
  parameter int MAX_OUTSTANDING = 64
) (
  input  wire logic          clk,
  input  wire logic          rst_n,
  input  wire logic          start_tg,
  input  wire logic [24:0]   cfg_base,
  input  wire logic [31:0]   cfg_words,
  input  wire logic [15:0]   cfg_passes,
  input  wire logic [15:0]   cfg_seg_len,
  input  wire logic [15:0]   cfg_seg_stride,
  output logic [31:0]        avail,
  input  wire logic [31:0]   rel,
  input  wire logic          win_req,
  input  wire logic [31:0]   win_base,
  output logic               win_valid,
  output logic [4*576-1:0]   win_data,
  input  wire logic          ch_clk,
  input  wire logic          ch_rst_n,
  output logic [24:0]        ch_addr,
  output logic               ch_read,
  input  wire logic          ch_ready,
  input  wire logic [575:0]  ch_rdata,
  input  wire logic          ch_rvalid,
  output logic [31:0]        ch_rd_words
);
  import tf_core_pkg::*;
  localparam int ROWS = RING_WORDS / 4;
  localparam int RW   = $clog2(ROWS);

  // =========================== channel clock domain ==========================================
  logic        st_s, st_d;
  tf_sync #(1) u_st (.clk(ch_clk), .d(start_tg), .q(st_s));

  // release pointer from the core (toggle handshake bus CDC)
  logic [31:0] rel_ch;
  tf_cdc_bus #(32) u_rel (.a_clk(clk), .a_rst_n(rst_n), .a_data(rel), .b_clk(ch_clk), .b_rst_n(ch_rst_n), .b_data(rel_ch));

  // request generator
  logic        active;
  logic [24:0] seg_base_addr, cur_addr;
  logic [15:0] seg_off;
  logic [31:0] left_in_pass;
  logic [15:0] passes_left;
  logic [31:0] issued, written;
  logic [24:0] base_q;
  logic [31:0] words_q;
  logic [15:0] seg_len_q, seg_stride_q;

  wire        accept      = ch_read & ch_ready;
  // Credits (WP-2.2b timing: registered, from registered counters). ch_read of cycle k + 1 uses
  // the counters of cycle k - 1; at most 2 requests are accepted in between and rel / written only
  // grow, so a margin of 2 keeps requested-not-released < RING_WORDS and requested-not-returned
  // < MAX_OUTSTANDING (2 entries of each are given up).
  logic       credit_ok;
  always_ff @(posedge ch_clk) begin
    credit_ok <= ((issued - rel_ch) + 32'd2 < 32'(RING_WORDS)) && ((issued - written) + 32'd2 < 32'(MAX_OUTSTANDING));
    if (!ch_rst_n) credit_ok <= 1'b0;
  end

  always_ff @(posedge ch_clk) begin
    st_d <= st_s;
    if (st_s != st_d) begin
      // new op: configuration is quasi-static (stable since before the start toggle)
      base_q        <= cfg_base;
      words_q       <= cfg_words;
      seg_len_q     <= cfg_seg_len;
      seg_stride_q  <= cfg_seg_stride;
      seg_base_addr <= cfg_base;
      cur_addr      <= cfg_base;
      seg_off       <= 16'd0;
      left_in_pass  <= cfg_words;
      passes_left   <= cfg_passes;
      active        <= (cfg_words != 32'd0) && (cfg_passes != 16'd0);
      ch_read       <= 1'b0;
    end else begin
      if (accept) begin
        issued <= issued + 32'd1;
        // advance the address sequence
        if (left_in_pass == 32'd1) begin
          if (passes_left == 16'd1) begin
            active <= 1'b0;
          end else begin
            passes_left   <= passes_left - 16'd1;
            left_in_pass  <= words_q;
            seg_base_addr <= base_q;
            cur_addr      <= base_q;
            seg_off       <= 16'd0;
          end
        end else begin
          left_in_pass <= left_in_pass - 32'd1;
          if (seg_len_q != 16'd0 && seg_off == seg_len_q - 16'd1) begin
            seg_off       <= 16'd0;
            seg_base_addr <= seg_base_addr + 25'(seg_stride_q);
            cur_addr      <= seg_base_addr + 25'(seg_stride_q);
          end else begin
            seg_off  <= seg_off + 16'd1;
            cur_addr <= cur_addr + 25'd1;
          end
        end
      end
      // present the next request (registered Avalon outputs)
      ch_read <= active && credit_ok && !(accept && left_in_pass == 32'd1 && passes_left == 16'd1);
    end
    if (!ch_rst_n) begin
      st_d    <= 1'b0;
      active  <= 1'b0;
      ch_read <= 1'b0;
      issued  <= 32'd0;
    end
  end
  // The request presented this cycle is cur_addr; it is held until accepted.
  assign ch_addr = cur_addr;

  // read data -> ring (in order). Two register stages (WP-2.2b timing): the DDR port's read
  // register sits at the EMIF I/O column, the ~60 M20Ks of the ring are spread around it.
  logic [575:0] wdata_p, wdata_r;
  logic         wvalid_p, wvalid_r;
  always_ff @(posedge ch_clk) begin
    wvalid_p <= ch_rvalid;
    wdata_p  <= ch_rdata;
    wvalid_r <= wvalid_p;
    wdata_r  <= wdata_p;
    if (wvalid_r) written <= written + 32'd1;
    if (ch_rvalid) ch_rd_words <= ch_rd_words + 32'd1;
    if (!ch_rst_n) begin
      wvalid_p    <= 1'b0;
      wvalid_r    <= 1'b0;
      written     <= 32'd0;
      ch_rd_words <= 32'd0;
    end
  end

  // written count -> core (Gray, single-step increments)
  logic [31:0] wr_gray;
  always_ff @(posedge ch_clk) begin
    wr_gray <= bin2gray(written + (wvalid_r ? 32'd1 : 32'd0));
    if (!ch_rst_n) wr_gray <= 32'd0;
  end

  // ============================== ring RAM ==================================================
  logic [575:0] bank_q [4];
  logic [RW-1:0] rrow [4];
  logic          rd_en;
  for (genvar b = 0; b < 4; b++) begin : g_bank
    tf_sdp_ram_dc #(.W(576), .D(ROWS), .OREG(1'b1)) u_bank (
      .wclk(ch_clk), .we(wvalid_r && written[1:0] == 2'(b)), .waddr(written[RW+1:2]), .wdata(wdata_r),
      .rclk(clk), .re(rd_en), .raddr(rrow[b]), .rdata(bank_q[b])
    );
  end

  // ============================== core clock domain ==========================================
  logic [31:0] wr_gray_s;
  tf_sync #(32) u_wg (.clk(clk), .d(wr_gray), .q(wr_gray_s));
  always_ff @(posedge clk) begin
    avail <= gray2bin(wr_gray_s);
    if (!rst_n) avail <= 32'd0;
  end

  // window read: bank b supplies word base + ((b - base) mod 4)
  assign rd_en = win_req;
  always_comb begin
    for (int b = 0; b < 4; b++) begin
      logic [31:0] w;
      w = win_base + 32'((2'(b) - win_base[1:0]) & 2'b11);
      rrow[b] = w[RW+1:2];
    end
  end
  // latency 3: bank address register, bank output register, word rotation register
  logic [1:0]  q_v;
  logic [1:0]  q_rot [2];
  always_ff @(posedge clk) begin
    q_v       <= {q_v[0], win_req};
    q_rot[0]  <= win_base[1:0];
    q_rot[1]  <= q_rot[0];
    win_valid <= q_v[1];
    for (int j = 0; j < 4; j++) win_data[576*j +: 576] <= bank_q[(q_rot[1] + 2'(j)) & 2'b11];
    if (!rst_n) begin
      q_v       <= 2'b00;
      win_valid <= 1'b0;
    end
  end
endmodule

// Toggle-handshake bus CDC: b_data follows a_data (sampled snapshots, always self-consistent).
module tf_cdc_bus #(
  parameter int W = 32
) (
  input  wire logic         a_clk,
  input  wire logic         a_rst_n,
  input  wire logic [W-1:0] a_data,
  input  wire logic         b_clk,
  input  wire logic         b_rst_n,
  output logic      [W-1:0] b_data
);
  logic [W-1:0] hold;
  logic         req, ack_s, ack;
  logic         req_s, req_d;
  // A side: when the previous snapshot was acknowledged, take a new one and toggle req
  tf_sync #(1) u_ack (.clk(a_clk), .d(ack), .q(ack_s));
  always_ff @(posedge a_clk) begin
    if (ack_s == req) begin
      hold <= a_data;
      req  <= ~req;
    end
    if (!a_rst_n) begin
      req  <= 1'b0;
      hold <= '0;
    end
  end
  // B side: on a req edge the snapshot is stable -> capture, then acknowledge
  tf_sync #(1) u_req (.clk(b_clk), .d(req), .q(req_s));
  always_ff @(posedge b_clk) begin
    req_d <= req_s;
    if (req_s != req_d) begin
      b_data <= hold;
      ack    <= req_s;
    end
    if (!b_rst_n) begin
      req_d  <= 1'b0;
      ack    <= 1'b0;
      b_data <= '0;
    end
  end
endmodule

`default_nettype wire
