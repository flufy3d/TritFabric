// TritFabric WP-2.2b - equivalence test: tf_fx_round_f32_p4 (4 stages) vs tf_fx_round_f32
// (2 stages) for the accumulator widths W = 136 (Q4_K / Q6_K) and W = 384 (BF16 / F32 rows).
// Random magnitudes with every leading-one position, sparse / dense / all-ones tails (sticky and
// tie cases), f0 over normal, subnormal, overflow and underflow ranges, sticky_in, force.
//   pwsh fpga/sim/run_sim.ps1 -FxRound          (400,000 vectors per width)
`timescale 1ns / 1ps
`default_nettype none

module tb_fx_round_pair #(
  parameter int W = 384,
  parameter int N = 400000
) (
  input  wire logic clk,
  input  wire logic rst_n,
  output int        n_cmp,
  output int        n_bad,
  output logic      fin
);
  logic               v, sg, st, fe;
  logic [W-1:0]       mag;
  logic signed [13:0] f0;
  logic [31:0]        fv;
  logic               ov_a, ov_b;
  logic [31:0]        r_a, r_b;
  tf_fx_round_f32 #(.W(W), .EW(14)) u_a (
    .clk(clk), .rst_n(rst_n), .in_valid(v), .mag(mag), .sign(sg), .f0(f0), .sticky_in(st),
    .force_en(fe), .force_val(fv), .out_valid(ov_a), .res(r_a)
  );
  tf_fx_round_f32_p4 #(.W(W), .EW(14)) u_b (
    .clk(clk), .rst_n(rst_n), .in_valid(v), .mag(mag), .sign(sg), .f0(f0), .sticky_in(st),
    .force_en(fe), .force_val(fv), .out_valid(ov_b), .res(r_b)
  );

  logic [31:0] q [$];
  int sent;
  always @(posedge clk) begin
    if (!rst_n) begin
      v <= 1'b0; sent <= 0; n_cmp <= 0; n_bad <= 0; fin <= 1'b0;
    end else begin
      // stimulus
      if (sent < N && ($urandom_range(99) < 85)) begin
        int p, kind;
        logic [W-1:0] m;
        kind = $urandom_range(9);
        p    = $urandom_range(W - 1);
        m    = '0;
        for (int i = 0; i < W; i += 32) m[i +: 32] = $urandom;   // (truncated at the top)
        case (kind)
          0: m = '0;                                              // exact zero
          1: begin m = '0; m[p] = 1'b1; end                       // power of two
          2: begin m = '1; m = m >> (W - 1 - p); end              // all ones below p
          3: begin                                                // tie: 1 at p, 1 at p-25, rest 0
               m = '0; m[p] = 1'b1;
               if (p >= 25) m[p - 25] = 1'b1;
               if (p >= 24 && $urandom_range(1)) m[p - 24] = 1'b1;
             end
          4: begin                                                // sticky only far below
               m = '0; m[p] = 1'b1; m[$urandom_range(p)] = 1'b1;
             end
          default: m = m >> (W - 1 - p) | ({{(W-1){1'b0}}, 1'b1} << p);   // random below p
        endcase
        mag <= m;
        sg  <= $urandom_range(1);
        st  <= ($urandom_range(3) == 0);
        fe  <= ($urandom_range(199) == 0);
        fv  <= $urandom;
        // f0: mostly the in-use ranges (Q-K Emax - 206, FP Emax - 367), plus extremes
        case ($urandom_range(3))
          0: f0 <= 14'sd0 - 14'($urandom_range(206));
          1: f0 <= 14'sd0 - 14'(112 + $urandom_range(255));
          2: f0 <= 14'sd0 - 14'(W + 140) + 14'($urandom_range(W + 300));
          default: f0 <= 14'sd0 - 14'($urandom_range(600)) + 14'sd150;
        endcase
        v    <= 1'b1;
        sent <= sent + 1;
      end else begin
        v <= 1'b0;
      end
      // reference (latency 2) -> queue; DUT (latency 4) -> compare
      if (ov_a) q.push_back(r_a);
      if (ov_b) begin
        logic [31:0] e;
        if (q.size() == 0) begin
          $error("W=%0d: p4 result without reference", W);
          n_bad <= n_bad + 1;
        end else begin
          e = q.pop_front();
          n_cmp <= n_cmp + 1;
          if (e !== r_b) begin
            n_bad <= n_bad + 1;
            if (n_bad < 10) $display("W=%0d MISMATCH ref %h p4 %h", W, e, r_b);
          end
        end
      end
      if (sent == N && !v && !ov_a && !ov_b && q.size() == 0) fin <= 1'b1;
    end
  end
endmodule

module tb_fx_round_p4;
  logic clk = 1'b0, rst_n = 1'b0;
  always #2 clk = ~clk;
  int c0, b0, c1, b1;
  logic f0, f1;
  tb_fx_round_pair #(.W(384), .N(400000)) u_w384 (.clk(clk), .rst_n(rst_n), .n_cmp(c0), .n_bad(b0), .fin(f0));
  tb_fx_round_pair #(.W(136), .N(400000)) u_w136 (.clk(clk), .rst_n(rst_n), .n_cmp(c1), .n_bad(b1), .fin(f1));
  // f32_rne_int8 / f32_to_f16_rne (Q8_0 quantizer) vs their 2-stage splits: every exponent, both
  // signs, random mantissas plus single-bit / two-bit / all-ones-below patterns (ties, sticky)
  int cv_n, cv_bad;
  task automatic cv_check(input logic [31:0] x);
    if (tf_core_pkg::f32_rne_int8(x) !== tf_core_pkg::f32_rne_int8_b(tf_core_pkg::f32_rne_int8_a(x))) begin
      if (cv_bad < 10) $display("INT8 MISMATCH x=%h", x);
      cv_bad++;
    end
    if (tf_core_pkg::f32_to_f16_rne(x) !== tf_core_pkg::f32_to_f16_rne_b(tf_core_pkg::f32_to_f16_rne_a(x))) begin
      if (cv_bad < 10) $display("F16 MISMATCH x=%h", x);
      cv_bad++;
    end
    cv_n++;
  endtask
  initial begin
    cv_n = 0;
    cv_bad = 0;
    for (int e = 0; e < 256; e++)
      for (int sg = 0; sg < 2; sg++) begin
        for (int t = 0; t < 1024; t++) cv_check({1'(sg), 8'(e), 23'($urandom)});
        for (int b = 0; b < 23; b++) begin
          cv_check({1'(sg), 8'(e), 23'(1 << b)});
          cv_check({1'(sg), 8'(e), 23'((1 << b) | (1 << (b + 1)))});
          cv_check({1'(sg), 8'(e), 23'((1 << b) - 1)});
          cv_check({1'(sg), 8'(e), 23'((1 << b) | 1)});
        end
        cv_check({1'(sg), 8'(e), 23'h7FFFFF});
      end
  end

  initial begin
    repeat (5) @(posedge clk);
    rst_n = 1'b1;
    wait (f0 && f1);
    @(posedge clk);
    $display("FXROUND W=384: %0d compared, %0d mismatches", c0, b0);
    $display("FXROUND W=136: %0d compared, %0d mismatches", c1, b1);
    $display("FXROUND CONVERT: %0d values x 2 conversions, %0d mismatches", cv_n, cv_bad);
    if (b0 == 0 && b1 == 0 && c0 == 400000 && c1 == 400000 && cv_bad == 0 && cv_n > 500000) $display("FXROUND PASS");
    else $display("FXROUND FAIL");
    $finish;
  end
endmodule

`default_nettype wire
