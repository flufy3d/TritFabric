// TritFabric WP-2.2a - generic synthesizable primitives (Quartus Prime Pro 25.1 inference
// templates for Arria 10 M20K / MLAB, synchronizers, shallow FIFOs).

`default_nettype none

// N-flop synchronizer for single bits or Gray-coded / quasi-static buses.
module tf_sync #(
  parameter int W      = 1,
  parameter int STAGES = 2
) (
  input  wire logic         clk,
  input  wire logic [W-1:0] d,
  output logic      [W-1:0] q
);
  (* altera_attribute = "-name SYNCHRONIZER_IDENTIFICATION FORCED_IF_ASYNCHRONOUS" *)
  logic [W-1:0] s [STAGES];
  always_ff @(posedge clk) begin
    s[0] <= d;
    for (int i = 1; i < STAGES; i++) s[i] <= s[i-1];
  end
  assign q = s[STAGES-1];
endmodule

// Simple dual-port RAM, one clock, registered read (M20K / MLAB inference template).
// Read-during-write to the same address returns the OLD data (never relied upon).
module tf_sdp_ram #(
  parameter int W = 32,
  parameter int D = 512,
  parameter int AW = (D <= 2) ? 1 : $clog2(D)
) (
  input  wire logic          clk,
  input  wire logic          we,
  input  wire logic [AW-1:0] waddr,
  input  wire logic [W-1:0]  wdata,
  input  wire logic          re,
  input  wire logic [AW-1:0] raddr,
  output logic      [W-1:0]  rdata
);
  logic [W-1:0] mem [D];
  always_ff @(posedge clk) begin
    if (we) mem[waddr] <= wdata;
    if (re) rdata <= mem[raddr];
  end
endmodule

// Simple dual-port RAM with independent write / read clocks (DDR ring buffer).
module tf_sdp_ram_dc #(
  parameter int W = 576,
  parameter int D = 512,
  parameter int AW = $clog2(D)
) (
  input  wire logic          wclk,
  input  wire logic          we,
  input  wire logic [AW-1:0] waddr,
  input  wire logic [W-1:0]  wdata,
  input  wire logic          rclk,
  input  wire logic          re,
  input  wire logic [AW-1:0] raddr,
  output logic      [W-1:0]  rdata
);
  logic [W-1:0] mem [D];
  always_ff @(posedge wclk) if (we) mem[waddr] <= wdata;
  always_ff @(posedge rclk) if (re) rdata <= mem[raddr];
endmodule

// Shallow first-word-fall-through FIFO in registers (D <= ~16). push when full is dropped
// (callers size D for their worst case and assert never-full in simulation).
module tf_fifo_reg #(
  parameter int W = 32,
  parameter int D = 4
) (
  input  wire logic         clk,
  input  wire logic         rst_n,
  input  wire logic         push,
  input  wire logic [W-1:0] din,
  input  wire logic         pop,
  output logic      [W-1:0] dout,
  output logic              empty,
  output logic              full,
  output logic [$clog2(D+1)-1:0] count
);
  localparam int PW = (D <= 2) ? 1 : $clog2(D);
  logic [W-1:0]  mem [D];
  logic [PW-1:0] wp, rp;
  wire do_pop  = pop & ~empty;
  wire do_push = push & (~full | do_pop);
  assign empty = (count == '0);
  assign full  = (count == D[$clog2(D+1)-1:0]);
  assign dout  = mem[rp];
  always_ff @(posedge clk) begin
    if (do_push) begin
      mem[wp] <= din;
      wp <= (wp == PW'(D - 1)) ? '0 : wp + 1'b1;
    end
    if (do_pop) rp <= (rp == PW'(D - 1)) ? '0 : rp + 1'b1;
    count <= count + (do_push ? 1'b1 : 1'b0) - (do_pop ? 1'b1 : 1'b0);
    if (!rst_n) begin
      wp <= '0;
      rp <= '0;
      count <= '0;
    end
  end
`ifndef SYNTHESIS
  always_ff @(posedge clk) if (rst_n && push && full && !pop)
    $error("%m: push into a full FIFO");
`endif
endmodule

`default_nettype wire
