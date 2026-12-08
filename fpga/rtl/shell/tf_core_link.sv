// TritFabric WP-2.2b - PCIe core clock <-> matrix-core clock link.
//
//   descriptor : 512-bit TfFpgaDesc + activation beat count, held in the PCIe domain and handed
//                over with a toggle handshake (quasi-static capture, tfcdc_hold -> tfcdc_bdata).
//   activations: 256-bit beat async FIFO -> feeder -> tf_matrix_core.act_wr. The feeder forwards
//                exactly `act_beats` beats per descriptor; if the core finishes (validation
//                error: it never starts its loader) before taking them, the rest are dropped,
//                so the next descriptor always starts on its own first beat. A descriptor is
//                presented to the core only after the previous one's beats are all gone.
//   results    : tf_matrix_core.out_rd beats + one DONE record per descriptor through a single
//                async FIFO. The core raises `done` only after its last output beat has been
//                handed over, so DONE {seq, err_flags, cycles} arrives in order after the data:
//                the PCIe side never races a done pulse against data still in a FIFO.
//   time base  : a free-running core-clock count (Gray-coded crossing) for TIME / cycles.
//   WP-2.2b timing: register slices (tf_rslice) on the PCIe-side activation input and result
//   output (long hops between the PCIe executor and the core), local reset copies.

`default_nettype none

module tf_core_link #(
  parameter int ACT_DEPTH = 32,
  parameter int OUT_DEPTH = 32
) (
  // ---- PCIe core clock ----
  input  wire logic          p_clk,
  input  wire logic          p_rst,
  input  wire logic          ds_valid,
  output logic               ds_ready,
  input  wire logic [511:0]  ds_desc,
  input  wire logic [31:0]   ds_act_beats,
  input  wire logic          a_valid,
  output logic               a_ready,
  input  wire logic [255:0]  a_data,
  output logic               o_valid,
  input  wire logic          o_ready,
  output logic [255:0]       o_data,
  output logic [3:0]         o_nw,
  output logic               o_last,
  output logic               o_done,         // 1: o_data = {cycles[63:0], err[31:0], seq[31:0]}
  output logic [63:0]        p_now,
  // ---- matrix-core clock ----
  input  wire logic          c_clk,
  input  wire logic          c_rst,
  output logic               desc_valid,
  output logic [511:0]       desc,
  input  wire logic          desc_ready,
  output logic               act_wr_valid,
  output logic [255:0]       act_wr_data,
  input  wire logic          act_wr_ready,
  input  wire logic          out_rd_valid,
  output logic               out_rd_ready,
  input  wire logic [255:0]  out_rd_data,
  input  wire logic [3:0]    out_rd_nwords,
  input  wire logic          out_rd_last,
  input  wire logic          done,
  input  wire logic [31:0]   done_seq,
  input  wire logic [31:0]   err_flags,
  input  wire logic [63:0]   cycles
);
  logic p_rst_q, c_rst_q;
  always_ff @(posedge p_clk) p_rst_q <= p_rst;
  always_ff @(posedge c_clk) c_rst_q <= c_rst;

  // ===================================== descriptor ==========================================
  logic [543:0] tfcdc_hold;
  logic         req, ack, ack_s, req_s, req_d;
  tf_cdc_sync #(1) u_ack (.clk(p_clk), .d(ack), .q(ack_s));
  assign ds_ready = (ack_s == req);
  always_ff @(posedge p_clk) begin
    if (ds_valid && ds_ready) begin
      tfcdc_hold <= {ds_act_beats, ds_desc};
      req        <= ~req;
    end
    if (p_rst_q) req <= 1'b0;
  end

  (* preserve *) logic [543:0] tfcdc_bdata;
  logic         d_pend;
  logic [31:0]  act_left;
  logic         act_nz;                      // act_left != 0 (registered)
  logic         drop;
  tf_cdc_sync #(1) u_req (.clk(c_clk), .d(req), .q(req_s));
  assign desc       = tfcdc_bdata[511:0];
  assign desc_valid = d_pend && !act_nz;

  // ===================================== activations =========================================
  logic         as_v, as_r;
  logic [255:0] as_d;
  tf_rslice #(.W(256)) u_as (
    .clk(p_clk), .rst(p_rst_q), .s_valid(a_valid), .s_ready(a_ready), .s_data(a_data),
    .m_valid(as_v), .m_ready(as_r), .m_data(as_d)
  );
  logic         af_v, af_take;
  logic [255:0] af_d;
  tf_afifo #(.W(256), .DEPTH(ACT_DEPTH)) u_act (
    .w_clk(p_clk), .w_rst(p_rst_q), .w_valid(as_v), .w_ready(as_r), .w_data(as_d), .w_level(),
    .r_clk(c_clk), .r_rst(c_rst_q), .r_valid(af_v), .r_ready(af_take), .r_data(af_d)
  );
  assign act_wr_valid = af_v && act_nz && !drop;
  assign act_wr_data  = af_d;
  assign af_take      = af_v && act_nz && (drop || act_wr_ready);

  always_ff @(posedge c_clk) begin
    req_d <= req_s;
    if (req_s != req_d) begin
      tfcdc_bdata <= tfcdc_hold;
      d_pend      <= 1'b1;
    end
    if (af_take) begin
      act_left <= act_left - 32'd1;
      act_nz   <= (act_left != 32'd1);
    end
    if (done && (act_nz || af_take)) drop <= 1'b1;
    if (desc_valid && desc_ready) begin
      d_pend   <= 1'b0;
      act_left <= tfcdc_bdata[543:512];
      act_nz   <= (tfcdc_bdata[543:512] != 32'd0);
      drop     <= 1'b0;
      ack      <= req_d;
    end
    if (c_rst_q) begin
      req_d    <= 1'b0;
      ack      <= 1'b0;
      d_pend   <= 1'b0;
      act_left <= 32'd0;
      act_nz   <= 1'b0;
      drop     <= 1'b0;
    end
  end

  // ===================================== results + DONE ======================================
  logic         done_pend;
  logic [127:0] done_rec;
  logic         ow_ready;
  wire          ow_valid = out_rd_valid || done_pend;
  wire  [261:0] ow_data  = out_rd_valid ? {1'b0, out_rd_last, out_rd_nwords, out_rd_data}
                                        : {1'b1, 1'b0, 4'd0, 128'd0, done_rec};
  assign out_rd_ready = ow_ready;
  always_ff @(posedge c_clk) begin
    if (done) begin
      done_pend <= 1'b1;
      done_rec  <= {cycles, err_flags, done_seq};
    end else if (done_pend && !out_rd_valid && ow_ready) begin
      done_pend <= 1'b0;
    end
    if (c_rst_q) done_pend <= 1'b0;
  end
  logic         ro_v, ro_r;
  logic [261:0] ro_d, or_d;
  tf_afifo #(.W(262), .DEPTH(OUT_DEPTH)) u_out (
    .w_clk(c_clk), .w_rst(c_rst_q), .w_valid(ow_valid), .w_ready(ow_ready), .w_data(ow_data), .w_level(),
    .r_clk(p_clk), .r_rst(p_rst_q), .r_valid(ro_v), .r_ready(ro_r), .r_data(ro_d)
  );
  tf_rslice #(.W(262)) u_os (
    .clk(p_clk), .rst(p_rst_q), .s_valid(ro_v), .s_ready(ro_r), .s_data(ro_d),
    .m_valid(o_valid), .m_ready(o_ready), .m_data(or_d)
  );
  assign o_done = or_d[261];
  assign o_last = or_d[260];
  assign o_nw   = or_d[259:256];
  assign o_data = or_d[255:0];

  // ===================================== time base ===========================================
  // Free-running core-clock count, low 32 bits crossed as a Gray counter (valid every PCIe
  // cycle, +-1 count, ~3 cycles of latency), extended to 64 bits in the PCIe domain by wrap
  // detection (the low half wraps every 21 s at 200 MHz).
  logic [31:0] tb_lo, tb_lo_d;
  logic [31:0] tb_hi;
  tf_cdc_count #(32) u_tb (
    .a_clk(c_clk), .a_rst(c_rst_q), .a_inc(1'b1), .a_count(),
    .b_clk(p_clk), .b_rst(p_rst_q), .b_count(tb_lo)
  );
  always_ff @(posedge p_clk) begin
    tb_lo_d <= tb_lo;
    if (tb_lo < tb_lo_d) tb_hi <= tb_hi + 32'd1;
    if (p_rst_q) begin
      tb_lo_d <= 32'd0;
      tb_hi   <= 32'd0;
    end
  end
  assign p_now = {tb_hi, tb_lo_d};

`ifndef SYNTHESIS
  always_ff @(posedge c_clk) if (!c_rst_q) begin
    if (done && done_pend) $error("%m: DONE record overrun");
    if (out_rd_valid && done_pend) $error("%m: output beat after done");
  end
`endif
endmodule

`default_nettype wire
