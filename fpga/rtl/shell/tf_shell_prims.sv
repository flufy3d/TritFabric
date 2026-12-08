// TritFabric WP-2.2b - shell clock-domain-crossing primitives.
//
// Every register that receives data from another clock domain has a unique name prefix so that
// fpga/shell/tf_shell.sdc can cut exactly these paths and nothing else:
//   tfcdc_s0   first synchronizer stage            (tf_cdc_sync)
//   tfcdc_bdata snapshot capture of a held word     (tf_cdc_word: tfcdc_hold -> tfcdc_bdata)
//   tfaf_rdata  async-FIFO output register          (tf_afifo: tfaf_mem -> tfaf_rdata)
// Sources of synchronized buses are always registers (no logic in front of a synchronizer), and
// multi-bit synchronized buses are Gray coded or quasi-static.
//
// tf_afifo follows the SRU shell's sru_afifo (Gray pointers, MLAB storage read combinationally
// into one output register, write side closed for 3 cycles after reset), which met timing next
// to the EMIF user ports on this board at 266.667 MHz (SRU board.md 3.7 / 3.9).

`default_nettype none

// Two-flop synchronizer (single bits, Gray-coded or quasi-static buses).
module tf_cdc_sync #(
  parameter int W = 1
) (
  input  wire logic         clk,
  input  wire logic [W-1:0] d,
  output logic      [W-1:0] q
);
  (* altera_attribute = "-name SYNCHRONIZER_IDENTIFICATION FORCED" *) logic [W-1:0] tfcdc_s0;
  (* altera_attribute = "-name SYNCHRONIZER_IDENTIFICATION FORCED" *) logic [W-1:0] tfcdc_s1;
  always_ff @(posedge clk) begin
    tfcdc_s0 <= d;
    tfcdc_s1 <= tfcdc_s0;
  end
  assign q = tfcdc_s1;
endmodule

// Toggle-handshake snapshot of a multi-bit word (counters, status words): b_data follows a_data
// with a latency of a few cycles; every b_data value is a self-consistent a_data snapshot.
module tf_cdc_word #(
  parameter int W = 32
) (
  input  wire logic         a_clk,
  input  wire logic         a_rst,
  input  wire logic [W-1:0] a_data,
  input  wire logic         b_clk,
  input  wire logic         b_rst,
  output logic      [W-1:0] b_data
);
  logic [W-1:0] tfcdc_hold;
  logic         req, ack, ack_s, req_s, req_d;
  (* preserve *) logic [W-1:0] tfcdc_bdata;
  tf_cdc_sync #(1) u_ack (.clk(a_clk), .d(ack), .q(ack_s));
  always_ff @(posedge a_clk) begin
    if (ack_s == req) begin
      tfcdc_hold <= a_data;
      req        <= ~req;
    end
    if (a_rst) begin
      req        <= 1'b0;
      tfcdc_hold <= '0;
    end
  end
  tf_cdc_sync #(1) u_req (.clk(b_clk), .d(req), .q(req_s));
  always_ff @(posedge b_clk) begin
    req_d <= req_s;
    if (req_s != req_d) begin
      tfcdc_bdata <= tfcdc_hold;
      ack         <= req_s;
    end
    if (b_rst) begin
      req_d       <= 1'b0;
      ack         <= 1'b0;
      tfcdc_bdata <= '0;
    end
  end
  assign b_data = tfcdc_bdata;
endmodule

// Gray-coded counter crossing: a monotonic counter that steps by at most 1 per a_clk cycle.
// b_count lags a_count by a few cycles and is never ahead of it.
module tf_cdc_count #(
  parameter int W = 32
) (
  input  wire logic         a_clk,
  input  wire logic         a_rst,
  input  wire logic         a_inc,
  output logic      [W-1:0] a_count,
  input  wire logic         b_clk,
  input  wire logic         b_rst,
  output logic      [W-1:0] b_count
);
  logic [W-1:0] gray, gray_s;
  always_ff @(posedge a_clk) begin
    if (a_inc) a_count <= a_count + 1'b1;
    gray <= (a_count + (a_inc ? 1'b1 : 1'b0)) ^ ((a_count + (a_inc ? 1'b1 : 1'b0)) >> 1);
    if (a_rst) begin
      a_count <= '0;
      gray    <= '0;
    end
  end
  tf_cdc_sync #(W) u_g (.clk(b_clk), .d(gray), .q(gray_s));
  always_ff @(posedge b_clk) begin
    for (int i = 0; i < W; i++) b_count[i] <= ^(gray_s >> i);
    if (b_rst) b_count <= '0;
  end
endmodule

// Asynchronous FIFO, Gray pointers, MLAB storage, registered first-word-fall-through output.
//   w_ready is a register; w_level (write-side occupancy incl. the output register) can only be
//   over-estimated. DEPTH = words the writer may be ahead of the reader (power of two, >= 4).
//   After reset the write side stays closed for 3 cycles (pointer synchronizers settle).
module tf_afifo #(
  parameter int W     = 32,
  parameter int DEPTH = 16,
  localparam int AW   = $clog2(DEPTH),
  localparam int CW   = $clog2(DEPTH + 1)
) (
  input  wire logic          w_clk,
  input  wire logic          w_rst,
  input  wire logic          w_valid,
  output logic               w_ready,
  input  wire logic [W-1:0]  w_data,
  output logic [CW-1:0]      w_level,
  input  wire logic          r_clk,
  input  wire logic          r_rst,
  output logic               r_valid,
  input  wire logic          r_ready,
  output logic [W-1:0]       r_data
);
  (* ramstyle = "MLAB, no_rw_check" *) logic [W-1:0] tfaf_mem [0:DEPTH-1];

  function automatic logic [AW:0] b2g(input logic [AW:0] b);
    return b ^ (b >> 1);
  endfunction
  function automatic logic [AW:0] g2b(input logic [AW:0] g);
    logic [AW:0] b;
    b[AW] = g[AW];
    for (int i = AW - 1; i >= 0; i--) b[i] = b[i+1] ^ g[i];
    return b;
  endfunction

  // ---- write side ----
  logic [AW:0] wbin, wgray, rgray_s;
  logic [1:0]  warm;
  wire         w_inc    = w_valid && w_ready;
  wire  [AW:0] wbin_nxt = wbin + (w_inc ? 1'b1 : 1'b0);
  wire  [AW:0] wgray_nx = b2g(wbin_nxt);
  logic [AW:0] rgray;
  tf_cdc_sync #(AW + 1) u_rp (.clk(w_clk), .d(rgray), .q(rgray_s));
  always_ff @(posedge w_clk) begin
    if (w_rst) begin
      wbin    <= '0;
      wgray   <= '0;
      w_ready <= 1'b0;
      w_level <= '0;
      warm    <= 2'd0;
    end else if (warm != 2'd3) begin
      warm    <= warm + 2'd1;
      w_ready <= 1'b0;
      w_level <= '0;
    end else begin
      wbin    <= wbin_nxt;
      wgray   <= wgray_nx;
      w_ready <= (wgray_nx != {~rgray_s[AW:AW-1], rgray_s[AW-2:0]});
      w_level <= CW'(wbin_nxt - g2b(rgray_s));
    end
  end
  always_ff @(posedge w_clk) if (w_inc) tfaf_mem[wbin[AW-1:0]] <= w_data;

  // ---- read side ----
  logic [AW:0]  rbin, wgray_s;
  logic         rv;
  logic [W-1:0] tfaf_rdata;
  wire          take    = rv && r_ready;
  wire          cur_ne  = (rgray != wgray_s);
  wire          next_ne = (b2g(rbin + 1'b1) != wgray_s);
  wire  [AW:0]  rbin_p1 = rbin + 1'b1;
  wire  [AW-1:0] raddr  = take ? rbin_p1[AW-1:0] : rbin[AW-1:0];
  tf_cdc_sync #(AW + 1) u_wp (.clk(r_clk), .d(wgray), .q(wgray_s));
  always_ff @(posedge r_clk) begin
    if (r_rst) begin
      rbin  <= '0;
      rgray <= '0;
      rv    <= 1'b0;
    end else if (take) begin
      rbin  <= rbin_p1;
      rgray <= b2g(rbin_p1);
      rv    <= next_ne;
      if (next_ne) tfaf_rdata <= tfaf_mem[raddr];
    end else if (!rv && cur_ne) begin
      tfaf_rdata <= tfaf_mem[raddr];
      rv         <= 1'b1;
    end
  end
  assign r_valid = rv;
  assign r_data  = tfaf_rdata;

`ifndef SYNTHESIS
  initial if (DEPTH < 4 || (DEPTH & (DEPTH - 1)) != 0) $fatal(1, "tf_afifo: DEPTH must be a power of two >= 4");
`endif
endmodule

// Single-clock show-ahead FIFO for shallow skid buffers (D power of two). The storage is kept in
// registers (ramstyle "logic", WP-2.2b timing): an inferred M20K / MLAB would put its ~2 ns
// unregistered read on every dout path at the 256 MHz PCIe core clock.
module tf_sfifo #(
  parameter int W = 32,
  parameter int D = 4,
  localparam int AW = (D <= 2) ? 1 : $clog2(D),
  localparam int CW = $clog2(D + 1)
) (
  input  wire logic         clk,
  input  wire logic         rst,
  input  wire logic         push,
  input  wire logic [W-1:0] din,
  input  wire logic         pop,
  output logic      [W-1:0] dout,
  output logic              empty,
  output logic              full,
  output logic [CW-1:0]     count
);
  (* ramstyle = "logic" *) logic [W-1:0] mem [D];
  logic [AW-1:0] wp, rp;
  assign empty = (count == '0);
  assign full  = (count == CW'(D));
  assign dout  = mem[rp];
  wire do_pop  = pop && !empty;
  wire do_push = push && !full;
  always_ff @(posedge clk) begin
    if (do_push) begin
      mem[wp] <= din;
      wp <= (wp == AW'(D - 1)) ? '0 : wp + 1'b1;
    end
    if (do_pop) rp <= (rp == AW'(D - 1)) ? '0 : rp + 1'b1;
    count <= count + (do_push ? 1'b1 : 1'b0) - (do_pop ? 1'b1 : 1'b0);
    if (rst) begin
      wp    <= '0;
      rp    <= '0;
      count <= '0;
    end
  end
`ifndef SYNTHESIS
  always_ff @(posedge clk) if (!rst && push && full) $error("%m: push into a full FIFO");
  always_ff @(posedge clk) if (!rst && pop && empty) $error("%m: pop from an empty FIFO");
`endif
endmodule

// Full-throughput register slice (2-entry skid buffer): m_valid / m_data and s_ready are
// registers, so a long hop between two blocks becomes a register-to-register path.
module tf_rslice #(
  parameter int W = 32
) (
  input  wire logic         clk,
  input  wire logic         rst,
  input  wire logic         s_valid,
  output logic              s_ready,
  input  wire logic [W-1:0] s_data,
  output logic              m_valid,
  input  wire logic         m_ready,
  output logic      [W-1:0] m_data
);
  logic         v0, v1;
  logic [W-1:0] d0, d1;
  assign m_valid = v0;
  assign m_data  = d0;
  assign s_ready = !v1;
  wire   pop  = v0 && m_ready;
  wire   push = s_valid && !v1;
  always_ff @(posedge clk) begin
    if (pop) begin
      if (v1) begin
        d0 <= d1;
        v1 <= 1'b0;
      end else if (push) begin
        d0 <= s_data;
      end else begin
        v0 <= 1'b0;
      end
    end else if (push) begin
      if (!v0) begin
        d0 <= s_data;
        v0 <= 1'b1;
      end else begin
        d1 <= s_data;
        v1 <= 1'b1;
      end
    end
    if (rst) begin
      v0 <= 1'b0;
      v1 <= 1'b0;
    end
  end
endmodule

`default_nettype wire
