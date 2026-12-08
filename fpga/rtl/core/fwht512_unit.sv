// TritFabric WP-2.2a - streaming 9-stage Sylvester FWHT-512 (bit-exact to M3 fwht512.cpp).
//
// M3 / ggml_compute_forward_fwht: x *= 1/sqrtf(512) (one FP32 multiply), then the butterfly
// passes len = 1, 2, 4, ..., 256, each butterfly an exact (u + v, u - v) pair rounded RNE. Any
// schedule that applies the same passes in the same order is bit-identical (fwht512.cpp header),
// so this unit streams LANES elements / cycle through:
//   scale     LANES FP32 multipliers                                  (latency LF)
//   len < LANES   in-vector butterfly stages, LANES adders each         (latency LA)
//   len >= LANES  single-path delay-feedback (SDF) stages, one add/sub unit per lane:
//                 group of 2D vectors (D = len / LANES): the first D are stored (FIFO A); each
//                 of the next D is paired with its partner -> emits u + v now and parks (u, v)
//                 in FIFO B; the D differences u - v are emitted during the next group's first
//                 half, when the adder is otherwise idle -> 100 % adder use, natural output order.
// Throughput: LANES elements / cycle (128 cycles per 512-block at LANES = 4), blocks back to
// back, any input bubbles allowed. 36 add/sub + 4 mul units at LANES = 4.
// Note: a stage emits its last differences only after the block's final input, so the caller
// streams whole 512-element blocks; the output keeps the input order and the per-vector tag.

`default_nettype none

module fwht512_unit #(
  parameter int LANES = 4,
  parameter int TW    = 16
) (
  input  wire logic                  clk,
  input  wire logic                  rst_n,
  input  wire logic                  in_valid,
  input  wire logic [32*LANES-1:0]   in_x,      // element LANES*c + i at [32i +: 32]
  input  wire logic [TW-1:0]         in_tag,
  output logic                       out_valid,
  output logic [32*LANES-1:0]        out_x,
  output logic [TW-1:0]              out_tag
);
  localparam int LF = tf_core_pkg::FP_LAT_FMA;
  localparam int NSTAGE = 9;
  localparam logic [31:0] SCALE = 32'h3D35_04F3;   // 1.0f / sqrtf(512.0f)

  // ---- scale -------------------------------------------------------------------------------
  logic                v [NSTAGE+1];
  logic [32*LANES-1:0] x [NSTAGE+1];
  logic [TW-1:0]       t [NSTAGE+1];

  for (genvar i = 0; i < LANES; i++) begin : g_scale
    tf_fp32_fma u_mul (
      .clk(clk), .rst_n(rst_n), .in_valid(in_valid), .a(in_x[32*i +: 32]), .b(SCALE), .c(32'h8000_0000),
      .out_valid(), .r(x[0][32*i +: 32])
    );
  end
  tf_delay_v #(LF) d_v0 (.clk(clk), .rst_n(rst_n), .d(in_valid), .q(v[0]));
  tf_delay #(TW, LF) d_t0 (.clk(clk), .d(in_tag), .q(t[0]));

  // ---- 9 butterfly passes ------------------------------------------------------------------
  for (genvar s = 0; s < NSTAGE; s++) begin : g_stage
    if ((1 << s) < LANES) begin : g_vec
      tf_fwht_vec_stage #(.LANES(LANES), .S(s), .TW(TW)) u_st (
        .clk(clk), .rst_n(rst_n), .in_valid(v[s]), .in_x(x[s]), .in_tag(t[s]),
        .out_valid(v[s+1]), .out_x(x[s+1]), .out_tag(t[s+1])
      );
    end else begin : g_sdf
      tf_fwht_sdf_stage #(.LANES(LANES), .D((1 << s) / LANES), .TW(TW)) u_st (
        .clk(clk), .rst_n(rst_n), .in_valid(v[s]), .in_x(x[s]), .in_tag(t[s]),
        .out_valid(v[s+1]), .out_x(x[s+1]), .out_tag(t[s+1])
      );
    end
  end

  assign out_valid = v[NSTAGE];
  assign out_x     = x[NSTAGE];
  assign out_tag   = t[NSTAGE];
endmodule

// In-vector butterfly pass len = 2^S < LANES: lane i (bit S clear) -> x[i] + x[i+len],
// lane i (bit S set) -> x[i-len] - x[i].
module tf_fwht_vec_stage #(
  parameter int LANES = 4,
  parameter int S     = 0,
  parameter int TW    = 16
) (
  input  wire logic                clk,
  input  wire logic                rst_n,
  input  wire logic                in_valid,
  input  wire logic [32*LANES-1:0] in_x,
  input  wire logic [TW-1:0]       in_tag,
  output logic                     out_valid,
  output logic [32*LANES-1:0]      out_x,
  output logic [TW-1:0]            out_tag
);
  localparam int LA = tf_core_pkg::FP_LAT_ADD;
  localparam int LEN = 1 << S;
  for (genvar i = 0; i < LANES; i++) begin : g_lane
    localparam bit HI = ((i >> S) & 1) == 1;
    localparam int  U = HI ? i - LEN : i;
    localparam int  V = HI ? i : i + LEN;
    tf_fp32_add u_add (
      .clk(clk), .rst_n(rst_n), .in_valid(in_valid), .a(in_x[32*U +: 32]), .b(in_x[32*V +: 32]), .sub(HI),
      .out_valid(), .r(out_x[32*i +: 32])
    );
  end
  tf_delay_v #(LA) d_v (.clk(clk), .rst_n(rst_n), .d(in_valid), .q(out_valid));
  tf_delay #(TW, LA) d_t (.clk(clk), .d(in_tag), .q(out_tag));
endmodule

// Single-path delay-feedback butterfly pass over vectors D apart (len = D * LANES).
module tf_fwht_sdf_stage #(
  parameter int LANES = 4,
  parameter int D     = 1,
  parameter int TW    = 16
) (
  input  wire logic                clk,
  input  wire logic                rst_n,
  input  wire logic                in_valid,
  input  wire logic [32*LANES-1:0] in_x,
  input  wire logic [TW-1:0]       in_tag,
  output logic                     out_valid,
  output logic [32*LANES-1:0]      out_x,
  output logic [TW-1:0]            out_tag
);
  localparam int LA  = tf_core_pkg::FP_LAT_ADD;
  localparam int VW  = 32 * LANES;
  localparam int CW  = $clog2(2 * D);       // input counter mod 2D
  localparam int IW  = (D <= 1) ? 1 : $clog2(D);
  localparam bit USE_RAM = (D >= 8);

  logic [CW-1:0] cnt;
  logic          phase_b;
  assign phase_b = cnt[CW-1];                 // cnt >= D

  // FIFO A: (vector, tag) k of the first half, read back by vector k of the second half
  logic [VW+TW-1:0] a_rd;
  // FIFO B: (u, v, tag) of the second half, drained one per cycle during the next first half
  logic [IW:0]   b_cnt;
  logic [IW-1:0] b_wp, b_rp;
  logic [2*VW+TW-1:0] b_rd;
  logic          b_pop;

  wire take_a = in_valid & ~phase_b;
  wire take_b = in_valid &  phase_b;
  wire [IW-1:0] k = (D == 1) ? '0 : IW'(cnt);  // index within the half
  assign b_pop = ~take_b & (b_cnt != '0);

  if (USE_RAM) begin : g_ram
    // look-ahead read address: entry needed next cycle
    logic [CW-1:0] cnt_n;
    logic [IW-1:0] b_rp_n;
    assign cnt_n  = cnt + (in_valid ? 1'b1 : 1'b0);
    assign b_rp_n = b_rp + (b_pop ? 1'b1 : 1'b0);
    tf_sdp_ram #(.W(VW+TW), .D(D)) u_a (
      .clk(clk), .we(take_a), .waddr(k), .wdata({in_x, in_tag}), .re(1'b1), .raddr(IW'(cnt_n)), .rdata(a_rd)
    );
    tf_sdp_ram #(.W(2*VW+TW), .D(D)) u_b (
      .clk(clk), .we(take_b), .waddr(b_wp), .wdata({a_rd[VW+TW-1:TW], in_x, in_tag}), .re(1'b1), .raddr(b_rp_n),
      .rdata(b_rd)
    );
  end else begin : g_reg
    (* ramstyle = "logic" *) logic [VW+TW-1:0]   am [D];
    (* ramstyle = "logic" *) logic [2*VW+TW-1:0] bm [D];
    always_ff @(posedge clk) begin
      if (take_a) am[k] <= {in_x, in_tag};
      if (take_b) bm[b_wp] <= {a_rd[VW+TW-1:TW], in_x, in_tag};
    end
    assign a_rd = am[k];
    assign b_rd = bm[b_rp];
  end

  always_ff @(posedge clk) begin
    if (in_valid) cnt <= cnt + 1'b1;
    if (take_b) b_wp <= (b_wp == IW'(D - 1)) ? '0 : b_wp + 1'b1;
    if (b_pop)  b_rp <= (b_rp == IW'(D - 1)) ? '0 : b_rp + 1'b1;
    b_cnt <= b_cnt + (take_b ? 1'b1 : 1'b0) - (b_pop ? 1'b1 : 1'b0);
    if (!rst_n) begin
      cnt   <= '0;
      b_wp  <= '0;
      b_rp  <= '0;
      b_cnt <= '0;
    end
  end

  // adder operands: sum of (A[k], in) during the second half, else difference of a parked pair
  logic          op_v, op_sub;
  logic [VW-1:0] op_u, op_w;
  logic [TW-1:0] op_t;
  always_comb begin
    op_v   = take_b | b_pop;
    op_sub = ~take_b;
    if (take_b) begin
      op_u = a_rd[VW+TW-1:TW];
      op_w = in_x;
      op_t = a_rd[TW-1:0];          // sum lands at the position of u
    end else begin
      op_u = b_rd[2*VW+TW-1 -: VW];
      op_w = b_rd[VW+TW-1 -: VW];
      op_t = b_rd[TW-1:0];
    end
  end

  for (genvar i = 0; i < LANES; i++) begin : g_lane
    tf_fp32_add u_add (
      .clk(clk), .rst_n(rst_n), .in_valid(op_v), .a(op_u[32*i +: 32]), .b(op_w[32*i +: 32]), .sub(op_sub),
      .out_valid(), .r(out_x[32*i +: 32])
    );
  end
  tf_delay_v #(LA) d_v (.clk(clk), .rst_n(rst_n), .d(op_v), .q(out_valid));
  tf_delay #(TW, LA) d_t (.clk(clk), .d(op_t), .q(out_tag));

`ifndef SYNTHESIS
  always_ff @(posedge clk) if (rst_n && take_b && b_cnt == (IW+1)'(D))
    $error("%m: FIFO B overflow");
`endif
endmodule

`default_nettype wire
