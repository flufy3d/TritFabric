// TritFabric WP-2.2b P1 - tf_dsp_sumof2 (explicit Arria 10 twentynm_mac, m18x18_sumof2) checked
// bit by bit against the exact signed sum ax * ay + bx * by, 2-cycle latency (Questa 2024.1,
// Quartus 25.1 atom library twentynm_ver).
//   phase 1: every (ax, ay) pair (7b x 8b, 32,768) with random (bx, by)
//   phase 2: every (bx, by) pair with random (ax, ay)
//   phase 3: the K-quant operand ranges (weights -32..31, activations -128..127) at the extremes
//   phase 4: 1,000,000 random operand sets
// Pass = 0 mismatches; also checks that the output is never X once the pipeline is full.

`timescale 1ns / 1ps
`default_nettype none

module tb_dsp_sumof2;
  localparam int XW = 7, YW = 8, RW = 16;
  logic clk = 1'b0;
  always #2.857 clk = ~clk;

  logic signed [XW-1:0] ax, bx;
  logic signed [YW-1:0] ay, by;
  logic signed [RW-1:0] r;
  tf_dsp_sumof2 #(.XW(XW), .YW(YW), .RW(RW)) dut (
    .clk(clk), .ax(ax), .ay(ay), .bx(bx), .by(by), .r(r)
  );

  // expected value, delayed like the DSP (input registers + output register)
  logic signed [RW-1:0] e [2];
  int unsigned n_cmp = 0, n_bad = 0, n_x = 0;
  int unsigned cyc = 0;
  always @(posedge clk) begin
    e[0] <= RW'(32'(ax) * 32'(ay) + 32'(bx) * 32'(by));
    e[1] <= e[0];
    cyc  <= cyc + 1;
    if (cyc >= 3) begin
      n_cmp++;
      if ($isunknown(r)) begin
        n_x++;
        if (n_x <= 5) $display("X output at cycle %0d", cyc);
      end else if (r !== e[1]) begin
        n_bad++;
        if (n_bad <= 10) $display("MISMATCH cycle %0d: r = %0d, expected %0d", cyc, r, e[1]);
      end
    end
  end

  task automatic drive(input int a_x, input int a_y, input int b_x, input int b_y);
    ax <= XW'(a_x);
    ay <= YW'(a_y);
    bx <= XW'(b_x);
    by <= YW'(b_y);
    @(posedge clk);
  endtask

  int seed;
  initial begin
    seed = 20261208;
    void'($urandom(seed));
    ax = '0; ay = '0; bx = '0; by = '0;
    repeat (4) @(posedge clk);
    for (int i = 0; i < (1 << (XW + YW)); i++)
      drive(i >>> YW, i, $urandom, $urandom);
    for (int i = 0; i < (1 << (XW + YW)); i++)
      drive($urandom, $urandom, i >>> YW, i);
    for (int w0 = -32; w0 < 32; w0 += 1)
      for (int y0 = -128; y0 < 128; y0 += 127)
        for (int w1 = -32; w1 < 32; w1 += 63)
          for (int y1 = -128; y1 < 128; y1 += 255)
            drive(w0, y0, w1, y1);
    for (int i = 0; i < 1000000; i++)
      drive($urandom, $urandom, $urandom, $urandom);
    repeat (4) @(posedge clk);
    $display("DSP SUMOF2: %0d compared, %0d mismatches, %0d X", n_cmp, n_bad, n_x);
    if (n_bad == 0 && n_x == 0 && n_cmp > 1000000) $display("DSP SUMOF2 PASS");
    else $display("DSP SUMOF2 FAIL");
    $finish;
  end
endmodule

`default_nettype wire
