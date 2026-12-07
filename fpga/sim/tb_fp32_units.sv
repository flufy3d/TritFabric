// TritFabric WP-2.2a - bit-exact unit test of the RTL FP32 assist units against x86 vectors
// produced by fpga/sim/ref/fp32_ref_gen.cpp (same SSE/AVX2/FMA/F16C instructions as M3).
// Run: fpga/sim/run_sim.ps1 -FpUnits   (plusarg +FPDIR=<dir with fp_*.hex>)
`timescale 1ns / 1ps
`default_nettype none

module tb_fp32_units;
  import tf_core_pkg::*;

  logic clk = 1'b0;
  logic rst_n = 1'b0;
  always #2.5 clk = ~clk;

  string fpdir;
  string only;
  int    total_err = 0;

  function automatic bit is_nan(input logic [31:0] x);
    return (x[30:23] == 8'hFF) && (x[22:0] != 23'd0);
  endfunction
  function automatic bit same(input logic [31:0] x, input logic [31:0] y);
    return (is_nan(x) && is_nan(y)) || (x == y);
  endfunction

  // ---------------- DUTs ----------------
  logic        add_iv, add_sub, add_ov;
  logic [31:0] add_a, add_b, add_r;
  tf_fp32_add u_add (.clk(clk), .rst_n(rst_n), .in_valid(add_iv), .a(add_a), .b(add_b), .sub(add_sub), .out_valid(add_ov), .r(add_r));

  logic        fma_iv, fma_ov;
  logic [31:0] fma_a, fma_b, fma_c, fma_r;
  tf_fp32_fma u_fma (.clk(clk), .rst_n(rst_n), .in_valid(fma_iv), .a(fma_a), .b(fma_b), .c(fma_c), .out_valid(fma_ov), .r(fma_r));

  logic        div_iv, div_ov;
  logic [31:0] div_a, div_b, div_r;
  tf_fp32_div u_div (.clk(clk), .rst_n(rst_n), .in_valid(div_iv), .a(div_a), .b(div_b), .out_valid(div_ov), .r(div_r));

  logic        sl_iv, sl_ov;
  logic [31:0] sl_g, sl_u, sl_h;
  logic [31:0] sl_tag_i, sl_tag_o;
  tf_silu_mul #(.TW(32)) u_silu (.clk(clk), .rst_n(rst_n), .in_valid(sl_iv), .g(sl_g), .u(sl_u), .in_tag(sl_tag_i),
                                 .out_valid(sl_ov), .h(sl_h), .out_tag(sl_tag_o));

  logic         q_iv, q_ov;
  logic [127:0] q_x;
  logic [15:0]  q_tag_i, q_tag_o, q_d;
  logic [255:0] q_qs;
  tf_q8_0_quant #(.TW(16)) u_q80 (.clk(clk), .rst_n(rst_n), .in_valid(q_iv), .in_x(q_x), .in_tag(q_tag_i),
                                  .out_valid(q_ov), .out_qs(q_qs), .out_d(q_d), .out_tag(q_tag_o));

  // ---------------- generic stream checker ----------------
  task automatic run_add();
    int fd, n, errs, got;
    logic [31:0] a, b, r;
    int s;
    logic [31:0] exp_q[$];
    logic [95:0] in_q[$];
    fd = $fopen({fpdir, "/fp_add.hex"}, "r");
    if (fd == 0) $fatal(1, "cannot open fp_add.hex");
    while ($fscanf(fd, "%h %h %d %h", a, b, s, r) == 4) begin
      in_q.push_back({a, b, 31'd0, s[0]});
      exp_q.push_back(r);
    end
    $fclose(fd);
    n = in_q.size();
    errs = 0;
    got = 0;
    fork
      begin
        foreach (in_q[i]) begin
          @(negedge clk);
          add_iv = 1'b1; add_a = in_q[i][95:64]; add_b = in_q[i][63:32]; add_sub = in_q[i][0];
        end
        @(negedge clk) add_iv = 1'b0;
      end
      begin
        while (got < n) begin
          @(posedge clk);
          #0.1;
          if (add_ov) begin
            if (!same(add_r, exp_q[got])) begin
              if (errs < 10) $display("ADD mismatch #%0d: a=%h b=%h sub=%0d rtl=%h ref=%h", got,
                                      in_q[got][95:64], in_q[got][63:32], in_q[got][0], add_r, exp_q[got]);
              errs++;
            end
            got++;
          end
        end
      end
    join
    $display("[fp32_add ] %0d vectors, %0d mismatches", n, errs);
    total_err += errs;
  endtask

  task automatic run_fma();
    int fd, n, errs, got;
    logic [31:0] a, b, c, r;
    logic [31:0] exp_q[$];
    logic [95:0] in_q[$];
    fd = $fopen({fpdir, "/fp_fma.hex"}, "r");
    if (fd == 0) $fatal(1, "cannot open fp_fma.hex");
    while ($fscanf(fd, "%h %h %h %h", a, b, c, r) == 4) begin
      in_q.push_back({a, b, c});
      exp_q.push_back(r);
    end
    $fclose(fd);
    n = in_q.size();
    errs = 0;
    got = 0;
    fork
      begin
        foreach (in_q[i]) begin
          @(negedge clk);
          fma_iv = 1'b1; fma_a = in_q[i][95:64]; fma_b = in_q[i][63:32]; fma_c = in_q[i][31:0];
        end
        @(negedge clk) fma_iv = 1'b0;
      end
      begin
        while (got < n) begin
          @(posedge clk);
          #0.1;
          if (fma_ov) begin
            if (!same(fma_r, exp_q[got])) begin
              if (errs < 10) $display("FMA mismatch #%0d: a=%h b=%h c=%h rtl=%h ref=%h", got,
                                      in_q[got][95:64], in_q[got][63:32], in_q[got][31:0], fma_r, exp_q[got]);
              errs++;
            end
            got++;
          end
        end
      end
    join
    $display("[fp32_fma ] %0d vectors, %0d mismatches", n, errs);
    total_err += errs;
  endtask

  task automatic run_div();
    int fd, n, errs, got;
    logic [31:0] a, b, r;
    logic [31:0] exp_q[$];
    logic [63:0] in_q[$];
    fd = $fopen({fpdir, "/fp_div.hex"}, "r");
    if (fd == 0) $fatal(1, "cannot open fp_div.hex");
    while ($fscanf(fd, "%h %h %h", a, b, r) == 3) begin
      in_q.push_back({a, b});
      exp_q.push_back(r);
    end
    $fclose(fd);
    n = in_q.size();
    errs = 0;
    got = 0;
    fork
      begin
        foreach (in_q[i]) begin
          @(negedge clk);
          div_iv = 1'b1; div_a = in_q[i][63:32]; div_b = in_q[i][31:0];
        end
        @(negedge clk) div_iv = 1'b0;
      end
      begin
        while (got < n) begin
          @(posedge clk);
          #0.1;
          if (div_ov) begin
            if (!same(div_r, exp_q[got])) begin
              if (errs < 10) $display("DIV mismatch #%0d: a=%h b=%h rtl=%h ref=%h", got,
                                      in_q[got][63:32], in_q[got][31:0], div_r, exp_q[got]);
              errs++;
            end
            got++;
          end
        end
      end
    join
    $display("[fp32_div ] %0d vectors, %0d mismatches", n, errs);
    total_err += errs;
  endtask

  task automatic run_silu();
    int fd, n, errs, got;
    logic [31:0] g, u, h;
    logic [31:0] exp_q[$];
    logic [63:0] in_q[$];
    fd = $fopen({fpdir, "/fp_silu.hex"}, "r");
    if (fd == 0) $fatal(1, "cannot open fp_silu.hex");
    while ($fscanf(fd, "%h %h %h", g, u, h) == 3) begin
      in_q.push_back({g, u});
      exp_q.push_back(h);
    end
    $fclose(fd);
    n = in_q.size();
    errs = 0;
    got = 0;
    fork
      begin
        foreach (in_q[i]) begin
          @(negedge clk);
          sl_iv = 1'b1; sl_g = in_q[i][63:32]; sl_u = in_q[i][31:0]; sl_tag_i = i;
        end
        @(negedge clk) sl_iv = 1'b0;
      end
      begin
        while (got < n) begin
          @(posedge clk);
          #0.1;
          if (sl_ov) begin
            if (sl_tag_o != got) begin
              $display("SILU tag order error: got tag %0d expected %0d", sl_tag_o, got);
              errs++;
            end
            if (!same(sl_h, exp_q[got])) begin
              if (errs < 10) $display("SILU mismatch #%0d: g=%h u=%h rtl=%h ref=%h", got,
                                      in_q[got][63:32], in_q[got][31:0], sl_h, exp_q[got]);
              errs++;
            end
            got++;
          end
        end
      end
    join
    $display("[silu_mul ] %0d vectors, %0d mismatches", n, errs);
    total_err += errs;
  endtask

  task automatic run_q80();
    int fd, n, errs, got, rc;
    logic [31:0]   xv;
    logic [15:0]   d;
    logic [7:0]    qb;
    logic [1023:0] xs_q[$];
    logic [271:0]  exp_q[$];
    logic [1023:0] xs;
    logic [255:0]  qs;
    fd = $fopen({fpdir, "/fp_q80.hex"}, "r");
    if (fd == 0) $fatal(1, "cannot open fp_q80.hex");
    forever begin
      for (int i = 0; i < 32; i++) begin
        rc = $fscanf(fd, "%h", xv);
        if (rc != 1) break;
        xs[32*i +: 32] = xv;
      end
      if (rc != 1) break;
      rc = $fscanf(fd, "%h", d);
      for (int i = 0; i < 32; i++) begin
        rc = $fscanf(fd, "%h", qb);
        qs[8*i +: 8] = qb;
      end
      xs_q.push_back(xs);
      exp_q.push_back({d, qs});
    end
    $fclose(fd);
    n = xs_q.size();
    errs = 0;
    got = 0;
    fork
      begin
        foreach (xs_q[b]) begin
          for (int c = 0; c < 8; c++) begin
            @(negedge clk);
            q_iv = 1'b1; q_x = xs_q[b][128*c +: 128]; q_tag_i = b;
          end
          if (b % 5 == 3) begin  // occasional bubbles
            @(negedge clk) q_iv = 1'b0;
          end
        end
        @(negedge clk) q_iv = 1'b0;
      end
      begin
        while (got < n) begin
          @(posedge clk);
          #0.1;
          if (q_ov) begin
            if (q_tag_o != got[15:0] || q_d != exp_q[got][271:256] || q_qs != exp_q[got][255:0]) begin
              if (errs < 10) $display("Q8_0 mismatch blk %0d: tag=%0d d rtl=%h ref=%h qs rtl=%h ref=%h", got,
                                      q_tag_o, q_d, exp_q[got][271:256], q_qs, exp_q[got][255:0]);
              errs++;
            end
            got++;
          end
        end
      end
    join
    $display("[q8_0     ] %0d blocks, %0d mismatches", n, errs);
    total_err += errs;
  endtask

  // FWHT-512 against the M3 chain intermediates of the golden export (x -> dbg_xr), B = 16
  logic         fw_iv, fw_ov;
  logic [127:0] fw_x, fw_y;
  logic [15:0]  fw_ti, fw_to;
  fwht512_unit #(.LANES(4), .TW(16)) u_fwht (.clk(clk), .rst_n(rst_n), .in_valid(fw_iv), .in_x(fw_x), .in_tag(fw_ti),
                                             .out_valid(fw_ov), .out_x(fw_y), .out_tag(fw_to));

  function automatic logic [31:0] bswap(input logic [31:0] w);
    return {w[7:0], w[15:8], w[23:16], w[31:24]};
  endfunction

  task automatic run_fwht();
    int fd, n, errs, got, nb;
    logic [31:0] xin [32768];
    logic [31:0] xr  [32768];
    string vdir;
    if (!$value$plusargs("FULLDIR=%s", vdir)) vdir = "E:/Projects/TritFabric/runs/fpga-golden/vectors/full";
    fd = $fopen({vdir, "/ptq1_ffn_l0_B16_act_f32.bin"}, "rb");
    if (fd == 0) $fatal(1, "cannot open act_f32.bin");
    nb = $fread(xin, fd);
    $fclose(fd);
    fd = $fopen({vdir, "/ptq1_ffn_l0_B16_dbg_xr.bin"}, "rb");
    if (fd == 0) $fatal(1, "cannot open dbg_xr.bin");
    nb = $fread(xr, fd);
    $fclose(fd);
    n = 32768 / 4;
    errs = 0;
    got = 0;
    fork
      begin
        for (int c = 0; c < n; c++) begin
          @(negedge clk);
          fw_iv = 1'b1;
          for (int i = 0; i < 4; i++) fw_x[32*i +: 32] = bswap(xin[4*c + i]);
          fw_ti = c[15:0];
          if (c % 37 == 11) begin
            @(negedge clk) fw_iv = 1'b0;
          end
        end
        @(negedge clk) fw_iv = 1'b0;
      end
      begin
        while (got < n) begin
          @(posedge clk);
          #0.1;
          if (fw_ov) begin
            if (fw_to != got[15:0]) begin
              if (errs < 10) $display("FWHT order error: tag %0d expected %0d", fw_to, got);
              errs++;
            end
            for (int i = 0; i < 4; i++)
              if (fw_y[32*i +: 32] !== bswap(xr[4*got + i])) begin
                if (errs < 10) $display("FWHT mismatch elem %0d: rtl=%h ref=%h", 4*got + i, fw_y[32*i +: 32], bswap(xr[4*got + i]));
                errs++;
              end
            got++;
          end
        end
      end
    join
    $display("[fwht512  ] %0d vectors (64 blocks), %0d mismatches", n, errs);
    total_err += errs;
  endtask

  task automatic run_cvt();
    int fd, n, errs;
    logic [15:0] h, h2;
    logic [31:0] f, y;
    fd = $fopen({fpdir, "/fp_cvt.hex"}, "r");
    if (fd == 0) $fatal(1, "cannot open fp_cvt.hex");
    n = 0;
    errs = 0;
    while ($fscanf(fd, "%h %h %h %h", h, f, y, h2) == 4) begin
      if (!same(f16_to_f32(h), f)) begin
        if (errs < 10) $display("F16->F32 mismatch h=%h rtl=%h ref=%h", h, f16_to_f32(h), f);
        errs++;
      end
      if (f32_to_f16_rne(y) != h2) begin
        if (errs < 10) $display("F32->F16 mismatch f=%h rtl=%h ref=%h", y, f32_to_f16_rne(y), h2);
        errs++;
      end
      n++;
    end
    $fclose(fd);
    $display("[f16 cvt  ] %0d x 2 vectors, %0d mismatches", n, errs);
    total_err += errs;
  endtask

  initial begin
    if (!$value$plusargs("FPDIR=%s", fpdir)) fpdir = ".";
    {add_iv, fma_iv, div_iv, sl_iv, q_iv, fw_iv} = '0;
    repeat (4) @(posedge clk);
    rst_n = 1'b1;
    repeat (2) @(posedge clk);
    // +ONLY=<name> restricts the run to one unit (cvt, add, fma, div, silu, q80)
    if (!$value$plusargs("ONLY=%s", only)) only = "all";
    if (only == "all" || only == "cvt")  run_cvt();
    if (only == "all" || only == "add")  run_add();
    if (only == "all" || only == "fma")  run_fma();
    if (only == "all" || only == "div")  run_div();
    if (only == "all" || only == "silu") run_silu();
    if (only == "all" || only == "q80")  run_q80();
    if (only == "all" || only == "fwht") run_fwht();
    if (total_err == 0) $display("FP32 UNIT TESTS: PASS");
    else $display("FP32 UNIT TESTS: FAIL (%0d mismatches)", total_err);
    $finish;
  end
endmodule

`default_nettype wire
