// TritFabric WP-2.2a - tf_matrix_core golden-vector testbench (Questa Sim-64 2024.1).
//
// * clk 200 MHz core; ch0_clk / ch1_clk 266.667 MHz EMIF user clocks (independent phases).
// * Per channel an Avalon-MM burst-1 DDR4 read responder: fixed pipeline latency + random
//   `ready` back-pressure (LFSR), in-order rvalid, outstanding cap, address-range check.
// * Runs every compact WP-2.1 vector (13 cases x B = 1, 4, 16) from +VEC=<dir>: loads the
//   channel words, streams the activation beats (random valid gaps), issues the descriptor,
//   drains out_rd (random ready), and compares with *_out_ref.hex (M3) and *_out_exact.hex
//   (DSP model): rel L2, max |diff|, bit-exact words, lm_head Top-K index match, cycles, DDR
//   words and utilization. Gates: rel L2 <= 1e-4 (1e-3 fused FFN), Top-K indices 100 %.
// Plusargs: +VEC=<dir> +ONLY=<prefix> +LAT=<ddr cycles> +STALL=<percent> +REPORT=<file>
`timescale 1ns / 1ps
`default_nettype none

module tb_ddr_model #(
  parameter int DEPTH = 8192
) (
  input  wire logic         clk,
  input  wire logic         rst_n,
  input  wire logic [24:0]  addr,
  input  wire logic         read,
  output logic              ready,
  output logic [575:0]      rdata,
  output logic              rvalid,
  input  wire logic         op_active
);
  logic [575:0] mem [DEPTH];
  int unsigned  lat = 24;
  int unsigned  stall_pct = 15;
  int unsigned  max_out = 96;
  int unsigned  lo = 0, hi = 0;             // legal address range [lo, hi)
  int unsigned  words, first_req, last_rsp, op_cyc, cyc;
  bit           seen;
  int unsigned  bad_addr;
  logic [31:0]  lfsr = 32'h1234_5678;
  typedef struct { int unsigned t; int unsigned a; } req_t;
  req_t q[$];

  // plain always: the statistics are also reset by reset_stats() from the test sequence
  always @(posedge clk) begin
    cyc <= cyc + 1;
    lfsr <= {lfsr[30:0], lfsr[31] ^ lfsr[21] ^ lfsr[1] ^ lfsr[0]};
    rvalid <= 1'b0;
    if (op_active) op_cyc <= op_cyc + 1;
    if (read && ready) begin
      if (addr < lo || addr >= hi) begin
        bad_addr <= bad_addr + 1;
        $error("DDR read outside the op region: %0d not in [%0d, %0d)", addr, lo, hi);
      end
      q.push_back('{cyc + lat, addr});
      if (!seen) begin
        first_req <= cyc;
        seen <= 1'b1;
      end
    end
    if (q.size() != 0 && q[0].t <= cyc) begin
      rvalid   <= 1'b1;
      rdata    <= mem[q[0].a % DEPTH];
      words    <= words + 1;
      last_rsp <= cyc;
      void'(q.pop_front());
    end
    ready <= ((lfsr % 100) >= stall_pct) && (q.size() < max_out);
    if (!rst_n) begin
      ready <= 1'b0;
      rvalid <= 1'b0;
      q.delete();
    end
  end

  function automatic void reset_stats(int unsigned a_lo, int unsigned a_hi);
    lo = a_lo;
    hi = a_hi;
    words = 0;
    seen = 0;
    first_req = 0;
    last_rsp = 0;
    op_cyc = 0;
    bad_addr = 0;
  endfunction
endmodule

module tb_matrix_core;
  import tf_abi_pkg::*;

  // ---------------- clocks / resets ----------------
  logic clk = 1'b0, ch0_clk = 1'b0, ch1_clk = 1'b0;
  always #2.5 clk = ~clk;
  initial begin
    #0.7;
    forever #1.875 ch0_clk = ~ch0_clk;
  end
  initial begin
    #1.9;
    forever #1.875 ch1_clk = ~ch1_clk;
  end
  logic rst_n = 1'b0, ch0_rst_n = 1'b0, ch1_rst_n = 1'b0;

  // ---------------- DUT ----------------
  logic          desc_valid, desc_ready;
  logic [511:0]  desc;
  logic          act_wr_valid, act_wr_ready;
  logic [255:0]  act_wr_data;
  logic          out_rd_valid, out_rd_ready, out_rd_last;
  logic [255:0]  out_rd_data;
  logic [3:0]    out_rd_nwords;
  logic          done, busy;
  logic [31:0]   done_seq, err_flags;
  logic [63:0]   cycles, cycle_counter;
  logic [24:0]   ch0_addr, ch1_addr;
  logic          ch0_read, ch1_read, ch0_ready, ch1_ready, ch0_rvalid, ch1_rvalid;
  logic [575:0]  ch0_rdata, ch1_rdata;
  logic [31:0]   ch0_rd_words, ch1_rd_words;
  logic          op_active = 1'b0;

  tf_matrix_core dut (
    .clk(clk), .rst_n(rst_n),
    .desc_valid(desc_valid), .desc(desc), .desc_ready(desc_ready),
    .act_wr_valid(act_wr_valid), .act_wr_data(act_wr_data), .act_wr_ready(act_wr_ready),
    .out_rd_valid(out_rd_valid), .out_rd_ready(out_rd_ready), .out_rd_data(out_rd_data),
    .out_rd_nwords(out_rd_nwords), .out_rd_last(out_rd_last),
    .done(done), .done_seq(done_seq), .err_flags(err_flags), .cycles(cycles), .busy(busy),
    .cycle_counter(cycle_counter),
    .ch0_clk(ch0_clk), .ch0_rst_n(ch0_rst_n), .ch0_addr(ch0_addr), .ch0_read(ch0_read), .ch0_ready(ch0_ready),
    .ch0_rdata(ch0_rdata), .ch0_rvalid(ch0_rvalid), .ch0_rd_words(ch0_rd_words),
    .ch1_clk(ch1_clk), .ch1_rst_n(ch1_rst_n), .ch1_addr(ch1_addr), .ch1_read(ch1_read), .ch1_ready(ch1_ready),
    .ch1_rdata(ch1_rdata), .ch1_rvalid(ch1_rvalid), .ch1_rd_words(ch1_rd_words)
  );
  tb_ddr_model u_m0 (.clk(ch0_clk), .rst_n(ch0_rst_n), .addr(ch0_addr), .read(ch0_read), .ready(ch0_ready),
                     .rdata(ch0_rdata), .rvalid(ch0_rvalid), .op_active(op_active));
  tb_ddr_model u_m1 (.clk(ch1_clk), .rst_n(ch1_rst_n), .addr(ch1_addr), .read(ch1_read), .ready(ch1_ready),
                     .rdata(ch1_rdata), .rvalid(ch1_rvalid), .op_active(op_active));

  // ---------------- vector I/O ----------------
  int unsigned mon_period = 20000;
  int unsigned dump_n = 0;
  int unsigned case_limit = 400000;
  string vdir, only, report;
  logic [255:0] act_mem [];
  logic [31:0]  ref_w [], exa_w [], rtl_w [];
  int           n_act, n_ref, n_rtl;

  logic [575:0] wtmp [$];
  task automatic load_words(input string fn, output int n);
    int fd;
    logic [575:0] w;
    fd = $fopen(fn, "r");
    if (fd == 0) $fatal(1, "cannot open %s", fn);
    wtmp.delete();
    while ($fscanf(fd, "%h", w) == 1) wtmp.push_back(w);
    $fclose(fd);
    n = wtmp.size();
  endtask
  task automatic load_u32(input string fn, output logic [31:0] q [], output int n);
    int fd;
    logic [31:0] w;
    logic [31:0] tmp [$];
    fd = $fopen(fn, "r");
    if (fd == 0) $fatal(1, "cannot open %s", fn);
    while ($fscanf(fd, "%h", w) == 1) tmp.push_back(w);
    $fclose(fd);
    n = tmp.size();
    q = new[n];
    foreach (tmp[i]) q[i] = tmp[i];
  endtask
  task automatic load_act(input string fn, output int n);
    int fd;
    logic [255:0] w;
    logic [255:0] tmp [$];
    fd = $fopen(fn, "r");
    if (fd == 0) $fatal(1, "cannot open %s", fn);
    while ($fscanf(fd, "%h", w) == 1) tmp.push_back(w);
    $fclose(fd);
    n = tmp.size();
    act_mem = new[n];
    foreach (tmp[i]) act_mem[i] = tmp[i];
  endtask
  task automatic load_desc(input string fn, output logic [511:0] dv);
    int fd;
    fd = $fopen(fn, "r");
    if (fd == 0) $fatal(1, "cannot open %s", fn);
    void'($fscanf(fd, "%h", dv));
    $fclose(fd);
  endtask

  // ---------------- per-case run ----------------
  typedef struct {
    string name;
    int    B;
    string fmt;
    real   rel_l2, rel_l2_ex, max_abs;
    int    words, bit_ref, bit_exa;
    int    topk_match, topk_total;
    longint cyc;
    int    w0, w1;
    real   util_core, util_emif, util_stream;
    int    err;
    bit    pass;
    real   gate;
  } res_t;
  res_t results [$];
  int   lfsr_tb = 32'h0BAD_5EED;

  function automatic int rnd(int m);
    lfsr_tb = {lfsr_tb[30:0], lfsr_tb[31] ^ lfsr_tb[21] ^ lfsr_tb[1] ^ lfsr_tb[0]};
    return (lfsr_tb & 32'h7FFF_FFFF) % m;
  endfunction

  task automatic run_case(input string name, input int bsel);
    string pfx;
    tf_fpga_desc_t dd;
    logic [511:0] dv;
    int nw0, nw1, timeout;
    res_t r;
    real se, sr, sex, ma;
    bit act_done, op_done;
    pfx = $sformatf("%s/%s_B%0d", vdir, name, bsel);
    load_words({pfx, "_ch0.hex"}, nw0);
    foreach (wtmp[i]) u_m0.mem[i] = wtmp[i];
    load_words({pfx, "_ch1.hex"}, nw1);
    foreach (wtmp[i]) u_m1.mem[i] = wtmp[i];
    load_act({pfx, "_act.hex"}, n_act);
    load_u32({pfx, "_out_ref.hex"}, ref_w, n_ref);
    load_u32({pfx, "_out_exact.hex"}, exa_w, n_ref);
    load_desc({pfx, "_desc.hex"}, dv);
    dd = tf_fpga_desc_t'(dv);
    u_m0.reset_stats(dd.ch0_word_addr, dd.ch0_word_addr + dd.ch0_word_count);
    u_m1.reset_stats(dd.ch1_word_addr, dd.ch1_word_addr + dd.ch1_word_count);
    rtl_w = new[n_ref];
    n_rtl = 0;

    $display("  [tb] %0t %s B%0d loaded: ch0 %0d words, ch1 %0d words, %0d act beats, %0d ref words", $time, name, bsel,
             nw0, nw1, n_act, n_ref);
    // descriptor
    @(negedge clk);
    desc = dv;
    desc_valid = 1'b1;
    do @(posedge clk); while (!desc_ready);
    @(negedge clk);
    desc_valid = 1'b0;
    op_active = 1'b1;
    $display("  [tb] %0t descriptor accepted", $time);
    act_done = 1'b0;
    op_done = 1'b0;
    timeout = 0;
    fork
      begin : act_stream
        int i;
        i = 0;
        while (i < n_act && !op_done) begin
          @(negedge clk);
          if (rnd(100) < 85) begin
            act_wr_valid = 1'b1;
            act_wr_data  = act_mem[i];
          end else act_wr_valid = 1'b0;
          @(posedge clk);                       // handshake = pre-edge values (active region)
          if (act_wr_valid && act_wr_ready) i++;
        end
        @(negedge clk) act_wr_valid = 1'b0;
        act_done = 1'b1;
      end
      begin : out_drain
        while (!done) begin
          if (done) break;
          @(negedge clk);
          out_rd_ready = (rnd(100) < 80);
          @(posedge clk);                       // handshake = pre-edge values (active region)
          if (out_rd_valid && out_rd_ready) begin
            for (int k = 0; k < out_rd_nwords; k++) begin
              if (n_rtl < n_ref) rtl_w[n_rtl] = out_rd_data[32*k +: 32];
              n_rtl++;
            end
          end
          timeout++;
          if (timeout > case_limit) $fatal(1, "%s B%0d: timeout", name, bsel);
        end
        op_done = 1'b1;
        $display("  [tb] %0t done: seq=%0d err=%h cycles=%0d out words=%0d", $time, done_seq, err_flags, cycles, n_rtl);
      end
    join
    op_active = 1'b0;
    out_rd_ready = 1'b0;
    repeat (8) @(posedge clk);

    // metrics
    r.name = name;
    r.B = bsel;
    r.err = err_flags;
    r.cyc = cycles;
    r.w0 = u_m0.words;
    r.w1 = u_m1.words;
    r.util_core   = 100.0 * real'(u_m0.words + u_m1.words) / (2.0 * real'(cycles));
    r.util_emif   = 100.0 * real'(u_m0.words + u_m1.words) / real'(u_m0.op_cyc + u_m1.op_cyc);
    r.util_stream = 100.0 * real'(u_m0.words + u_m1.words) /
                    real'((u_m0.last_rsp - u_m0.first_req + 1) + (u_m1.last_rsp - u_m1.first_req + 1));
    r.words = n_ref;
    se = 0.0; sr = 0.0; sex = 0.0; ma = 0.0;
    r.bit_ref = 0;
    r.bit_exa = 0;
    r.topk_match = 0;
    r.topk_total = 0;
    begin
      bit tk;
      int k2;
      tk = dd.flags[TF_FL_TOPK];
      k2 = 2 * dd.aux16;
      for (int i = 0; i < n_ref; i++) begin
        real a, b, c;
        if (tk && (i % 2 == 1)) begin
          // index word: exact set match per token (order also reported via bit counts)
          r.topk_total++;
          for (int j = (i / k2) * k2 + 1; j < (i / k2 + 1) * k2; j += 2)
            if (rtl_w[j] == ref_w[i]) begin
              r.topk_match++;
              break;
            end
          if (rtl_w[i] == ref_w[i]) r.bit_ref++;
          if (rtl_w[i] == exa_w[i]) r.bit_exa++;
          continue;
        end
        a = $bitstoshortreal(rtl_w[i]);
        b = $bitstoshortreal(ref_w[i]);
        c = $bitstoshortreal(exa_w[i]);
        se  += (a - b) * (a - b);
        sex += (a - c) * (a - c);
        sr  += b * b;
        if ((a - b) > ma) ma = a - b;
        if ((b - a) > ma) ma = b - a;
        if (rtl_w[i] == ref_w[i]) r.bit_ref++;
        if (rtl_w[i] == exa_w[i]) r.bit_exa++;
      end
      r.rel_l2    = (sr > 0.0) ? $sqrt(se / sr) : $sqrt(se);
      r.rel_l2_ex = (sr > 0.0) ? $sqrt(sex / sr) : $sqrt(sex);
      r.max_abs   = ma;
      r.gate      = (name == "ptq1_ffn_l0") ? 1e-3 : 1e-4;
      r.pass      = (r.err == 0) && (n_rtl == n_ref) && (r.rel_l2 <= r.gate) && (u_m0.bad_addr == 0) && (u_m1.bad_addr == 0)
                    && (!tk || r.topk_match == r.topk_total);
    end
    case (dd.op)
      TF_OP_GEMM_PTQ1:       r.fmt = (dd.flags[TF_FL_FUSED_FFN]) ? "PTQ1_0 FFN" : "PTQ1_0";
      TF_OP_GEMM_Q4K:        r.fmt = "Q4_K";
      TF_OP_GEMM_Q6K:        r.fmt = "Q6_K";
      TF_OP_GEMM_BF16_FOR32: r.fmt = "BF16_FOR32";
      TF_OP_GEMM_BF16_RAW:   r.fmt = "BF16_RAW";
      TF_OP_GEMM_F32:        r.fmt = "F32";
      TF_OP_LM_HEAD_Q6K:     r.fmt = "LM_HEAD TopK";
      default:               r.fmt = "?";
    endcase
    if (n_rtl != n_ref) $display("  %s B%0d: got %0d output words, expected %0d", name, bsel, n_rtl, n_ref);
    if (dump_n > 0)
      for (int i = 0; i < dump_n && i < n_ref; i++)
        $display("    [%0d] rtl=%h (%g) ref=%h (%g) exact=%h", i, rtl_w[i], $bitstoshortreal(rtl_w[i]), ref_w[i],
                 $bitstoshortreal(ref_w[i]), exa_w[i]);
    $display("%-28s B=%-2d %-12s relL2=%9.3e (vs exact %9.3e) maxabs=%9.3e bitexact ref %0d/%0d exact %0d/%0d topk %0d/%0d cyc=%0d w0=%0d w1=%0d util core %5.1f%% emif %5.1f%% stream %5.1f%% err=%h %s",
             name, bsel, r.fmt, r.rel_l2, r.rel_l2_ex, r.max_abs, r.bit_ref, r.words, r.bit_exa, r.words,
             r.topk_match, r.topk_total, r.cyc, r.w0, r.w1, r.util_core, r.util_emif, r.util_stream, r.err,
             r.pass ? "PASS" : "FAIL");
    results.push_back(r);
  endtask

  // ---------------- progress / hang monitor ----------------
  always @(posedge clk) begin
    if (busy && (cycle_counter % mon_period == 0))
      $display("  [mon] cyc=%0d st=%0d avail=%0d/%0d rel=%0d/%0d pt_busy=%0d%0d dq_busy=%0d%0d eng_done=%b ld_busy=%0d as_lines=%0d w0=%0d w1=%0d",
               cycle_counter, dut.st, dut.avail[0], dut.avail[1], dut.rel_r[0], dut.rel_r[1],
               dut.pt_busy[0], dut.pt_busy[1], dut.dq_busy[0], dut.dq_busy[1], dut.eng_done, dut.ld_busy, dut.as_lines,
               u_m0.words, u_m1.words);
  end

  // ---------------- debug probes (+DBG) ----------------
  bit dbg = 0;
  always @(posedge clk) if (dbg) begin
    if (dut.g_eng[0].u_dq.tq_v)
      $display("  [dbg] tq: isM=%0d x0=%0d d=%h yd0=%h first=%0d last=%0d slot=%0d row=%0d emtok0=%0d emval0=%0d",
               dut.g_eng[0].u_dq.tq_isM, dut.g_eng[0].u_dq.tq_x[0], dut.g_eng[0].u_dq.tq_d, dut.g_eng[0].u_dq.tq_yd[0],
               dut.g_eng[0].u_dq.tq_first, dut.g_eng[0].u_dq.tq_last, dut.g_eng[0].u_dq.tq_slot, dut.g_eng[0].u_dq.tq_row,
               dut.g_eng[0].u_dq.em_tok[0], dut.g_eng[0].u_dq.em_val[0]);
    if (dut.g_eng[0].u_dq.m6.v)
      $display("  [dbg] m6: h=%0d xa0=%0d xm0=%0d first=%0d", dut.g_eng[0].u_dq.m6.h, dut.g_eng[0].u_dq.xa6[0],
               dut.g_eng[0].u_dq.xm6[0], dut.g_eng[0].u_dq.m6.first);
    if (dut.em_we) $display("  [dbg] emax[%0d] <= %0d", dut.em_tok, dut.em_val);
  end

  // ---------------- main ----------------
  string cases [13] = '{"ptq1_gate_l0", "ptq1_up_l0", "ptq1_down_l0", "ptq1_ffn_l0", "q4k_attn_q_l3", "q4k_ssm_out_l0",
                        "q6k_qkv_gate_l0", "q6k_attn_v_l3", "bf16for32_hc_attn_down_l0", "bf16for32_idx_q_l3",
                        "bf16raw_hc_attn_down_l0", "f32_router_l3", "lm_head_q6k"};
  int bs [3] = '{1, 4, 16};

  initial begin
    int npass, nrun, fd;
    int unsigned lat, st;
    if (!$value$plusargs("VEC=%s", vdir)) vdir = "E:/Projects/TritFabric/runs/fpga-golden/vectors/compact";
    if (!$value$plusargs("ONLY=%s", only)) only = "";
    if (!$value$plusargs("REPORT=%s", report)) report = "";
    if ($value$plusargs("LAT=%d", lat)) begin u_m0.lat = lat; u_m1.lat = lat; end
    if ($value$plusargs("STALL=%d", st)) begin u_m0.stall_pct = st; u_m1.stall_pct = st; end
    if ($value$plusargs("LIMIT=%d", st)) case_limit = st;
    if ($value$plusargs("MON=%d", st)) mon_period = st;
    if ($value$plusargs("DUMP=%d", st)) dump_n = st;
    if ($test$plusargs("DBG")) dbg = 1;
    desc_valid = 1'b0;
    act_wr_valid = 1'b0;
    out_rd_ready = 1'b0;
    repeat (10) @(posedge clk);
    rst_n = 1'b1;
    ch0_rst_n = 1'b1;
    ch1_rst_n = 1'b1;
    repeat (10) @(posedge clk);
    foreach (bs[j]) foreach (cases[i]) begin
      string pfx;
      pfx = $sformatf("%s_B%0d", cases[i], bs[j]);
      if (only != "" && only != pfx && only != cases[i]) continue;
      run_case(cases[i], bs[j]);
    end
    npass = 0;
    nrun = 0;
    $display("");
    $display("==================================================================================================================================");
    $display("| %-26s | %-2s | %-12s | %-9s | %-9s | %-9s | %-11s | %-8s | %-6s | %-6s | %-7s | %-7s | %-4s |",
             "case", "B", "format", "rel L2", "vs exact", "max_abs", "bit-exact", "cycles", "w0", "w1", "EMIF%", "core%", "gate");
    foreach (results[i]) begin
      nrun++;
      if (results[i].pass) npass++;
      $display("| %-26s | %-2d | %-12s | %9.2e | %9.2e | %9.2e | %5d/%-5d | %8d | %6d | %6d | %6.1f%% | %6.1f%% | %-4s |",
               results[i].name, results[i].B, results[i].fmt, results[i].rel_l2, results[i].rel_l2_ex, results[i].max_abs,
               results[i].bit_exa, results[i].words, results[i].cyc, results[i].w0, results[i].w1, results[i].util_emif,
               results[i].util_core, results[i].pass ? "PASS" : "FAIL");
    end
    $display("==================================================================================================================================");
    $display("GOLDEN VECTORS: %0d / %0d PASS", npass, nrun);
    if (report != "") begin
      fd = $fopen(report, "w");
      $fdisplay(fd, "case,B,format,rel_l2_ref,rel_l2_exact,max_abs,bitexact_ref,bitexact_exact,words,topk_match,topk_total,cycles,ddr_w0,ddr_w1,util_core_pct,util_emif_pct,util_stream_pct,err,pass");
      foreach (results[i])
        $fdisplay(fd, "%s,%0d,%s,%e,%e,%e,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%.2f,%.2f,%.2f,%h,%s", results[i].name, results[i].B,
                  results[i].fmt, results[i].rel_l2, results[i].rel_l2_ex, results[i].max_abs, results[i].bit_ref,
                  results[i].bit_exa, results[i].words, results[i].topk_match, results[i].topk_total, results[i].cyc,
                  results[i].w0, results[i].w1, results[i].util_core, results[i].util_emif, results[i].util_stream,
                  results[i].err, results[i].pass ? "PASS" : "FAIL");
      $fclose(fd);
    end
    $finish;
  end
endmodule

`default_nettype wire
