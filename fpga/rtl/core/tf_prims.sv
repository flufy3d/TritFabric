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

// Fixed-latency register pipeline: "hop" registers for long routes between the big blocks
// (WP-2.2b timing closure). Always flip-flops (never a shift-register RAM), and copies in
// different instances are never merged, so every consumer keeps its own nearby copy. No reset:
// valid bits flush through while the source is held in reset (power-up value 0).
module tf_pipe #(
  parameter int W = 1,
  parameter int N = 1
) (
  input  wire logic         clk,
  input  wire logic [W-1:0] d,
  output logic      [W-1:0] q
);
  if (N == 0) begin : g_wire
    assign q = d;
  end else begin : g_p
    (* dont_merge, altera_attribute = "-name AUTO_SHIFT_REGISTER_RECOGNITION OFF" *)
    logic [W-1:0] s [N] = '{default: '0};
    always @(posedge clk) begin
      s[0] <= d;
      for (int i = 1; i < N; i++) s[i] <= s[i-1];
    end
    assign q = s[N-1];
  end
endmodule

// Simple dual-port RAM, one clock, registered read (M20K / MLAB inference template).
// Read-during-write to the same address returns the OLD data (never relied upon).
// OREG = 1 adds the block's output register (read latency 2; the read enable only gates the
// address stage): an M20K without it has a ~2 ns clock-to-output (WP-2.2b timing).
module tf_sdp_ram #(
  parameter int W = 32,
  parameter int D = 512,
  parameter int AW = (D <= 2) ? 1 : $clog2(D),
  parameter bit OREG = 1'b0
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
  logic [W-1:0] q0;
  always_ff @(posedge clk) begin
    if (we) mem[waddr] <= wdata;
    if (re) q0 <= mem[raddr];
  end
  if (OREG) begin : g_oreg
    always_ff @(posedge clk) rdata <= q0;
  end else begin : g_noreg
    assign rdata = q0;
  end
endmodule

// Simple dual-port RAM with independent write / read clocks (DDR ring buffer).
module tf_sdp_ram_dc #(
  parameter int W = 576,
  parameter int D = 512,
  parameter int AW = $clog2(D),
  parameter bit OREG = 1'b0                    // output register (read latency 2), as tf_sdp_ram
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
  logic [W-1:0] q0;
  always_ff @(posedge wclk) if (we) mem[waddr] <= wdata;
  always_ff @(posedge rclk) if (re) q0 <= mem[raddr];
  if (OREG) begin : g_oreg
    always_ff @(posedge rclk) rdata <= q0;
  end else begin : g_noreg
    assign rdata = q0;
  end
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
  // registers, never an inferred RAM: an M20K / MLAB here has an unregistered ~2 ns read and a
  // fixed column location (WP-2.2b timing)
  (* ramstyle = "logic" *) logic [W-1:0]  mem [D];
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

// r = ax * ay + bx * by (all operands signed) in ONE Arria 10 variable-precision DSP block,
// mode m18x18_sumof2 (WP-2.2b P1: the K-quant 7b x 8b products moved out of ALMs). Input
// registers on all four operands and the output register: latency 2, no reset. The twentynm_mac
// atom is instantiated explicitly (no inference) in synthesis and in simulation: Questa links
// Quartus' Arria 10 atom library (eda/sim_lib/twentynm_atoms.v + mentor/twentynm_atoms_ncrypt.v,
// library twentynm_ver, see fpga/sim/run_sim.ps1), and fpga/sim/tb_dsp_sumof2.sv checks the atom
// bit by bit against the exact sum (every 7b x 8b operand pair of both multipliers + random).
// Operand widths: x <= 18, y <= 19 bits; r = low RW bits of the exact sum.
module tf_dsp_sumof2 #(
  parameter int XW = 7,
  parameter int YW = 8,
  parameter int RW = 16
) (
  input  wire logic                 clk,
  input  wire logic signed [XW-1:0] ax,
  input  wire logic signed [YW-1:0] ay,
  input  wire logic signed [XW-1:0] bx,
  input  wire logic signed [YW-1:0] by,
  output logic signed [RW-1:0]      r
);
  // No pre-adder. Synthesis: az / bz widths 0 and every unused port unconnected, as the Quartus
  // native MAC IP generates it (Quartus rejects a non-zero az / bz width in this mode). Simulation:
  // the Questa model of twentynm_mac returns X with zero-width az / bz, so there they are 1 bit
  // wide and tied to 0, and every port is connected (no vopt missing-port warnings); the
  // multiplier / adder / register configuration is the same in both.
`ifdef SYNTHESIS
  localparam int ZW = 0;
`else
  localparam int ZW = 1;
`endif
  twentynm_mac #(
    .operation_mode   ("m18x18_sumof2"),
    .ax_width         (XW),
    .ay_scan_in_width (YW),
    .az_width         (ZW),
    .bx_width         (XW),
    .by_width         (YW),
    .bz_width         (ZW),
    .result_a_width   (RW),
    .signed_max       ("true"),
    .signed_may       ("true"),
    .signed_mbx       ("true"),
    .signed_mby       ("true"),
    .ax_clock         ("0"),
    .ay_scan_in_clock ("0"),
    .bx_clock         ("0"),
    .by_clock         ("0"),
    .output_clock     ("0")
  ) u_mac (
    .ax(ax), .ay(ay), .bx(bx), .by(by), .clk({2'b00, clk}), .ena(3'b111), .aclr(2'b00),
`ifndef SYNTHESIS
    .az(1'b0), .bz(1'b0), .coefsela(3'd0), .coefselb(3'd0), .scanin({YW{1'b0}}), .chainin(64'd0),
    .loadconst(1'b0), .accumulate(1'b0), .negate(1'b0), .sub(1'b0),
    .resultb(), .scanout(), .chainout(), .dftout(),
`endif
    .resulta(r)
  );
endmodule

`default_nettype wire
