// TritFabric WP-2.2b - full-shell testbench (Questa Sim-64 2024.1).
//
// DUT = fpga/rtl/shell/tf_shell.sv (the real board top: resets, temperature, LEDs, register
// file, ring, DMA engine, core link, tf_matrix_core, both tf_ddr_ports). The Platform Designer
// system tf_shell_sys is replaced by the behavioral model below (same port names as the
// make_qsys.tcl exports):
//   * clocks: PCIe core 256 MHz, clk_core (IOPLL) 175 MHz, EMIF top / bottom user clocks
//     266.667 MHz (independent phases); PCIe application reset, IOPLL lock, EMIF calibration
//   * BAR0 master on regs_br_m0 (0x0000..0x7FFF) + 32 KiB scratch RAM model (0x8000..0xFFFF)
//   * read DMA mover: rd_ast_rx readyLatency 3 / 6-deep FIFO / ready = count < 3 (violations
//     fail), shuffled 1..16-beat bursts with gaps, status {done, ID} after the last write;
//     every 4th descriptor pair completes in swapped order (out-of-order statuses)
//   * write DMA mover: same sink rules, the real mover's read pattern (unaligned 1-beat head,
//     16-beat bursts, remainder burst, 1-beat dword tail), dword-exact host writes, <= 2 live
//   * TXS slave with random waitrequest; sparse 64-bit host memory (dwords)
//   * 2 x EMIF Avalon-MM slaves (576-bit words, burst 1, random waitrequest_n, 22..30-cycle
//     in-order read latency, <= 64 outstanding, byte enables must be all ones)
// Tests: BAR0 contract, NOP round trip + head write-back, H2D -> D2H DDR loopback on both
// channels (odd word counts, unaligned D2H destination, window addresses, DDR top), all compact
// WP-2.1 golden vectors as single-doorbell batches (OP_DMA_H2D_DDR weights + GEMM), strided
// outputs, error paths (bad op, bad address, core validation error + recovery), ring wrap.
`timescale 1ns / 1ps
`default_nettype none

// ============================================================================================
// EMIF user-port model
// ============================================================================================
module tb_emif_model (
  input  wire logic          clk,
  input  wire logic          rst_n,
  input  wire logic          read,
  input  wire logic          write,
  input  wire logic [24:0]   address,
  input  wire logic [575:0]  writedata,
  input  wire logic [6:0]    burstcount,
  input  wire logic [71:0]   byteenable,
  output logic               waitrequest_n,
  output logic [575:0]       readdata,
  output logic               readdatavalid
);
  logic [575:0] mem [int unsigned];
  int unsigned  stall_pct = 10;
  int unsigned  reads = 0, writes = 0, errors = 0;
  int unsigned  cyc = 0;
  logic [31:0]  lfsr = 32'hC0FF_EE11;
  typedef struct { int unsigned t; int unsigned a; } rq_t;
  rq_t q[$];
  initial begin
    waitrequest_n = 1'b0;
    readdatavalid = 1'b0;
  end
  always @(posedge clk) begin
    cyc <= cyc + 1;
    lfsr <= {lfsr[30:0], lfsr[31] ^ lfsr[21] ^ lfsr[1] ^ lfsr[0]};
    readdatavalid <= 1'b0;
    if (rst_n && waitrequest_n && (read || write)) begin
      if (read && write) begin errors++; $error("EMIF: read and write together"); end
      if (burstcount != 7'd1) begin errors++; $error("EMIF: burstcount %0d", burstcount); end
      if (write) begin
        if (byteenable != {72{1'b1}}) begin errors++; $error("EMIF: partial byte enable"); end
        mem[address] = writedata;
        writes++;
      end else begin
        q.push_back('{cyc + 22 + (lfsr % 9), address});
        reads++;
      end
    end
    if (q.size() != 0 && q[0].t <= cyc) begin
      readdatavalid <= 1'b1;
      readdata <= mem.exists(q[0].a) ? mem[q[0].a] : {16{36'hBAD_0DDE5}};
      void'(q.pop_front());
    end
    waitrequest_n <= rst_n && ((lfsr % 100) >= stall_pct) && (q.size() < 64);
    if (!rst_n) q.delete();
  end
endmodule

// ============================================================================================
// behavioral Platform Designer system
// ============================================================================================
module tf_shell_sys (
  input  wire          clk_100_clk,
  input  wire          reset_reset_n,
  output logic         clk_core_clk,
  output logic         pll_locked_export,
  input  wire          pll_reset_reset,
  input  wire          pcie_refclk_clk,
  input  wire          pcie_npor_npor,
  input  wire          pcie_npor_pin_perst,
  input  wire          pcie_hip_serial_rx_in0, pcie_hip_serial_rx_in1, pcie_hip_serial_rx_in2, pcie_hip_serial_rx_in3,
  input  wire          pcie_hip_serial_rx_in4, pcie_hip_serial_rx_in5, pcie_hip_serial_rx_in6, pcie_hip_serial_rx_in7,
  output logic         pcie_hip_serial_tx_out0, pcie_hip_serial_tx_out1, pcie_hip_serial_tx_out2, pcie_hip_serial_tx_out3,
  output logic         pcie_hip_serial_tx_out4, pcie_hip_serial_tx_out5, pcie_hip_serial_tx_out6, pcie_hip_serial_tx_out7,
  output logic         pcie_coreclk_clk,
  output logic         pcie_app_nreset_reset_n,
  input  wire [63:0]   pcie_txs_address,
  input  wire          pcie_txs_chipselect,
  input  wire [3:0]    pcie_txs_byteenable,
  output logic [31:0]  pcie_txs_readdata,
  input  wire [31:0]   pcie_txs_writedata,
  input  wire          pcie_txs_read,
  input  wire          pcie_txs_write,
  output logic         pcie_txs_readdatavalid,
  output logic         pcie_txs_waitrequest,
  input  wire          pcie_rd_ast_rx_valid,
  input  wire [159:0]  pcie_rd_ast_rx_data,
  output logic         pcie_rd_ast_rx_ready,
  output logic         pcie_rd_ast_tx_valid,
  output logic [31:0]  pcie_rd_ast_tx_data,
  input  wire          pcie_wr_ast_rx_valid,
  input  wire [159:0]  pcie_wr_ast_rx_data,
  output logic         pcie_wr_ast_rx_ready,
  output logic         pcie_wr_ast_tx_valid,
  output logic [31:0]  pcie_wr_ast_tx_data,
  output logic [63:0]  pcie_dma_rd_master_address,
  output logic         pcie_dma_rd_master_write,
  output logic [255:0] pcie_dma_rd_master_writedata,
  input  wire          pcie_dma_rd_master_waitrequest,
  output logic [4:0]   pcie_dma_rd_master_burstcount,
  output logic [31:0]  pcie_dma_rd_master_byteenable,
  output logic [63:0]  pcie_dma_wr_master_address,
  output logic         pcie_dma_wr_master_read,
  input  wire [255:0]  pcie_dma_wr_master_readdata,
  input  wire          pcie_dma_wr_master_waitrequest,
  output logic [4:0]   pcie_dma_wr_master_burstcount,
  input  wire          pcie_dma_wr_master_readdatavalid,
  input  wire          temp_corectl_corectl,
  input  wire          temp_reset_reset,
  output logic [9:0]   temp_tempout_tempout,
  output logic         temp_eoc_eoc,
  input  wire          regs_br_m0_waitrequest,
  input  wire [31:0]   regs_br_m0_readdata,
  input  wire          regs_br_m0_readdatavalid,
  output logic [0:0]   regs_br_m0_burstcount,
  output logic [31:0]  regs_br_m0_writedata,
  output logic [14:0]  regs_br_m0_address,
  output logic         regs_br_m0_write,
  output logic         regs_br_m0_read,
  output logic [3:0]   regs_br_m0_byteenable,
  output logic         regs_br_m0_debugaccess,
  // EMIF top
  input  wire          emif_top_global_reset_reset_sink_reset_n,
  input  wire          emif_top_pll_ref_clk_clock_sink_clk,
  input  wire          emif_top_oct_conduit_end_oct_rzqin,
  output wire [0:0]    emif_top_mem_conduit_end_mem_ck,
  output wire [0:0]    emif_top_mem_conduit_end_mem_ck_n,
  output wire [16:0]   emif_top_mem_conduit_end_mem_a,
  output wire [0:0]    emif_top_mem_conduit_end_mem_act_n,
  output wire [1:0]    emif_top_mem_conduit_end_mem_ba,
  output wire [0:0]    emif_top_mem_conduit_end_mem_bg,
  output wire [0:0]    emif_top_mem_conduit_end_mem_cke,
  output wire [0:0]    emif_top_mem_conduit_end_mem_cs_n,
  output wire [0:0]    emif_top_mem_conduit_end_mem_odt,
  output wire [0:0]    emif_top_mem_conduit_end_mem_reset_n,
  output wire [0:0]    emif_top_mem_conduit_end_mem_par,
  input  wire [0:0]    emif_top_mem_conduit_end_mem_alert_n,
  inout  wire [8:0]    emif_top_mem_conduit_end_mem_dqs,
  inout  wire [8:0]    emif_top_mem_conduit_end_mem_dqs_n,
  inout  wire [71:0]   emif_top_mem_conduit_end_mem_dq,
  inout  wire [8:0]    emif_top_mem_conduit_end_mem_dbi_n,
  output logic         emif_top_status_conduit_end_local_cal_success,
  output logic         emif_top_status_conduit_end_local_cal_fail,
  output logic         emif_top_emif_usr_reset_reset_source_reset_n,
  output logic         emif_top_emif_usr_clk_clock_source_clk,
  output wire          emif_top_ctrl_amm_avalon_slave_0_waitrequest_n,
  input  wire          emif_top_ctrl_amm_avalon_slave_0_read,
  input  wire          emif_top_ctrl_amm_avalon_slave_0_write,
  input  wire [24:0]   emif_top_ctrl_amm_avalon_slave_0_address,
  output wire [575:0]  emif_top_ctrl_amm_avalon_slave_0_readdata,
  input  wire [575:0]  emif_top_ctrl_amm_avalon_slave_0_writedata,
  input  wire [6:0]    emif_top_ctrl_amm_avalon_slave_0_burstcount,
  input  wire [71:0]   emif_top_ctrl_amm_avalon_slave_0_byteenable,
  output wire          emif_top_ctrl_amm_avalon_slave_0_readdatavalid,
  // EMIF bottom
  input  wire          emif_bot_global_reset_reset_sink_reset_n,
  input  wire          emif_bot_pll_ref_clk_clock_sink_clk,
  input  wire          emif_bot_oct_conduit_end_oct_rzqin,
  output wire [0:0]    emif_bot_mem_conduit_end_mem_ck,
  output wire [0:0]    emif_bot_mem_conduit_end_mem_ck_n,
  output wire [16:0]   emif_bot_mem_conduit_end_mem_a,
  output wire [0:0]    emif_bot_mem_conduit_end_mem_act_n,
  output wire [1:0]    emif_bot_mem_conduit_end_mem_ba,
  output wire [0:0]    emif_bot_mem_conduit_end_mem_bg,
  output wire [0:0]    emif_bot_mem_conduit_end_mem_cke,
  output wire [0:0]    emif_bot_mem_conduit_end_mem_cs_n,
  output wire [0:0]    emif_bot_mem_conduit_end_mem_odt,
  output wire [0:0]    emif_bot_mem_conduit_end_mem_reset_n,
  output wire [0:0]    emif_bot_mem_conduit_end_mem_par,
  input  wire [0:0]    emif_bot_mem_conduit_end_mem_alert_n,
  inout  wire [8:0]    emif_bot_mem_conduit_end_mem_dqs,
  inout  wire [8:0]    emif_bot_mem_conduit_end_mem_dqs_n,
  inout  wire [71:0]   emif_bot_mem_conduit_end_mem_dq,
  inout  wire [8:0]    emif_bot_mem_conduit_end_mem_dbi_n,
  output logic         emif_bot_status_conduit_end_local_cal_success,
  output logic         emif_bot_status_conduit_end_local_cal_fail,
  output logic         emif_bot_emif_usr_reset_reset_source_reset_n,
  output logic         emif_bot_emif_usr_clk_clock_source_clk,
  output wire          emif_bot_ctrl_amm_avalon_slave_0_waitrequest_n,
  input  wire          emif_bot_ctrl_amm_avalon_slave_0_read,
  input  wire          emif_bot_ctrl_amm_avalon_slave_0_write,
  input  wire [24:0]   emif_bot_ctrl_amm_avalon_slave_0_address,
  output wire [575:0]  emif_bot_ctrl_amm_avalon_slave_0_readdata,
  input  wire [575:0]  emif_bot_ctrl_amm_avalon_slave_0_writedata,
  input  wire [6:0]    emif_bot_ctrl_amm_avalon_slave_0_burstcount,
  input  wire [71:0]   emif_bot_ctrl_amm_avalon_slave_0_byteenable,
  output wire          emif_bot_ctrl_amm_avalon_slave_0_readdatavalid
);
  // ---------------- clocks / resets ----------------
  logic clk;                       // PCIe core clock
  real  pcie_half = 1.953;         // 256 MHz
  initial begin clk = 1'b0; forever #(pcie_half) clk = ~clk; end
  assign pcie_coreclk_clk = clk;
  initial begin clk_core_clk = 1'b0; #0.3; forever #2.857 clk_core_clk = ~clk_core_clk; end   // 175 MHz
  initial begin emif_top_emif_usr_clk_clock_source_clk = 1'b0; #0.7; forever #1.875 emif_top_emif_usr_clk_clock_source_clk = ~emif_top_emif_usr_clk_clock_source_clk; end
  initial begin emif_bot_emif_usr_clk_clock_source_clk = 1'b0; #1.9; forever #1.875 emif_bot_emif_usr_clk_clock_source_clk = ~emif_bot_emif_usr_clk_clock_source_clk; end
  initial begin
    pcie_app_nreset_reset_n = 1'b0;
    pll_locked_export = 1'b0;
    emif_top_emif_usr_reset_reset_source_reset_n = 1'b0;
    emif_bot_emif_usr_reset_reset_source_reset_n = 1'b0;
    emif_top_status_conduit_end_local_cal_success = 1'b0;
    emif_bot_status_conduit_end_local_cal_success = 1'b0;
    emif_top_status_conduit_end_local_cal_fail = 1'b0;
    emif_bot_status_conduit_end_local_cal_fail = 1'b0;
    #400  pll_locked_export = 1'b1;
    #200  pcie_app_nreset_reset_n = 1'b1;
    #1000 emif_top_emif_usr_reset_reset_source_reset_n = 1'b1;
          emif_top_status_conduit_end_local_cal_success = 1'b1;
    #300  emif_bot_emif_usr_reset_reset_source_reset_n = 1'b1;
          emif_bot_status_conduit_end_local_cal_success = 1'b1;
  end
  assign {pcie_hip_serial_tx_out0, pcie_hip_serial_tx_out1, pcie_hip_serial_tx_out2, pcie_hip_serial_tx_out3,
          pcie_hip_serial_tx_out4, pcie_hip_serial_tx_out5, pcie_hip_serial_tx_out6, pcie_hip_serial_tx_out7} = 8'h00;
  // temperature sensor: fixed code, end-of-conversion every 2 us
  initial begin
    temp_tempout_tempout = 10'd453;
    temp_eoc_eoc = 1'b0;
    forever begin #1900 temp_eoc_eoc = 1'b1; #100 temp_eoc_eoc = 1'b0; end
  end
  assign pcie_txs_readdata = 32'd0;
  assign pcie_txs_readdatavalid = 1'b0;

  // ---------------- EMIF models ----------------
  tb_emif_model u_e0 (
    .clk(emif_top_emif_usr_clk_clock_source_clk), .rst_n(emif_top_emif_usr_reset_reset_source_reset_n),
    .read(emif_top_ctrl_amm_avalon_slave_0_read), .write(emif_top_ctrl_amm_avalon_slave_0_write),
    .address(emif_top_ctrl_amm_avalon_slave_0_address), .writedata(emif_top_ctrl_amm_avalon_slave_0_writedata),
    .burstcount(emif_top_ctrl_amm_avalon_slave_0_burstcount), .byteenable(emif_top_ctrl_amm_avalon_slave_0_byteenable),
    .waitrequest_n(emif_top_ctrl_amm_avalon_slave_0_waitrequest_n), .readdata(emif_top_ctrl_amm_avalon_slave_0_readdata),
    .readdatavalid(emif_top_ctrl_amm_avalon_slave_0_readdatavalid)
  );
  tb_emif_model u_e1 (
    .clk(emif_bot_emif_usr_clk_clock_source_clk), .rst_n(emif_bot_emif_usr_reset_reset_source_reset_n),
    .read(emif_bot_ctrl_amm_avalon_slave_0_read), .write(emif_bot_ctrl_amm_avalon_slave_0_write),
    .address(emif_bot_ctrl_amm_avalon_slave_0_address), .writedata(emif_bot_ctrl_amm_avalon_slave_0_writedata),
    .burstcount(emif_bot_ctrl_amm_avalon_slave_0_burstcount), .byteenable(emif_bot_ctrl_amm_avalon_slave_0_byteenable),
    .waitrequest_n(emif_bot_ctrl_amm_avalon_slave_0_waitrequest_n), .readdata(emif_bot_ctrl_amm_avalon_slave_0_readdata),
    .readdatavalid(emif_bot_ctrl_amm_avalon_slave_0_readdatavalid)
  );

  // ---------------- bookkeeping ----------------
  int errors = 0;
  task automatic fail(input string msg);
    errors++;
    $display("# FAIL %s (t=%0t)", msg, $time);
  endtask

  // ---------------- host memory (dwords, sparse) ----------------
  logic [31:0] hmem [longint unsigned];
  function automatic logic [31:0] hrd(input logic [63:0] a);
    if (hmem.exists(a >> 2)) return hmem[a >> 2];
    return 32'hDEAD_BEEF;
  endfunction
  function automatic void hwr(input logic [63:0] a, input logic [31:0] d);
    hmem[a >> 2] = d;
  endfunction
  function automatic logic [7:0] hrd8(input logic [63:0] a);
    logic [31:0] w;
    w = hrd({a[63:2], 2'b00});
    return w[8*a[1:0] +: 8];
  endfunction
  function automatic void hwr8(input logic [63:0] a, input logic [7:0] b);
    logic [31:0] w;
    w = hrd({a[63:2], 2'b00});
    w[8*a[1:0] +: 8] = b;
    hmem[a >> 2] = w;
  endfunction

  // ---------------- BAR0 master ----------------
  logic [31:0] scratch_ram [8192];
  initial begin
    regs_br_m0_read = 1'b0;
    regs_br_m0_write = 1'b0;
    regs_br_m0_address = '0;
    regs_br_m0_writedata = '0;
    regs_br_m0_byteenable = 4'hF;
    regs_br_m0_burstcount = 1'b1;
    regs_br_m0_debugaccess = 1'b0;
  end
  semaphore bar_lock = new(1);
  int unsigned bar_ops = 0;
  task automatic wr32(input logic [15:0] a, input logic [31:0] d);
    bar_lock.get(1);
    if (a[15]) scratch_ram[a[14:2]] = d;
    else begin
      @(posedge clk);
      regs_br_m0_address   <= a[14:0];
      regs_br_m0_writedata <= d;
      regs_br_m0_write     <= 1'b1;
      @(posedge clk);
      regs_br_m0_write     <= 1'b0;
    end
    bar_ops++;
    bar_lock.put(1);
  endtask
  task automatic rd32(input logic [15:0] a, output logic [31:0] d);
    bar_lock.get(1);
    if (a[15]) d = scratch_ram[a[14:2]];
    else begin
      @(posedge clk);
      regs_br_m0_address <= a[14:0];
      regs_br_m0_read    <= 1'b1;
      @(posedge clk);
      regs_br_m0_read    <= 1'b0;
      while (!regs_br_m0_readdatavalid) @(posedge clk);
      d = regs_br_m0_readdata;
    end
    bar_ops++;
    bar_lock.put(1);
  endtask

  // ---------------- descriptor sinks (readyLatency 3, 6 deep, ready = count < 3) ----------------
  logic [159:0] rd_q [$], wr_q [$];
  logic [2:0]   rd_rdy_h = '0, wr_rdy_h = '0;
  initial begin
    pcie_rd_ast_rx_ready = 1'b0;
    pcie_wr_ast_rx_ready = 1'b0;
    pcie_rd_ast_tx_valid = 1'b0;
    pcie_wr_ast_tx_valid = 1'b0;
    pcie_dma_rd_master_write = 1'b0;
    pcie_dma_wr_master_read = 1'b0;
    pcie_txs_waitrequest = 1'b1;
  end
  int unsigned rd_desc_n = 0, wr_desc_n = 0, rd_beats = 0, wr_beats = 0, txs_writes = 0;
  int unsigned rd_bytes = 0, wr_bytes = 0;
  always @(posedge clk) begin
    if (pcie_rd_ast_rx_valid) begin
      if (!rd_rdy_h[2]) fail("read DMA descriptor valid without ready 3 cycles earlier");
      rd_q.push_back(pcie_rd_ast_rx_data);
      rd_desc_n++;
      if (rd_q.size() > 6) fail("read DMA descriptor FIFO overflow");
    end
    if (pcie_wr_ast_rx_valid) begin
      if (!wr_rdy_h[2]) fail("write DMA descriptor valid without ready 3 cycles earlier");
      wr_q.push_back(pcie_wr_ast_rx_data);
      wr_desc_n++;
      if (wr_q.size() > 6) fail("write DMA descriptor FIFO overflow");
    end
    rd_rdy_h <= {rd_rdy_h[1:0], pcie_rd_ast_rx_ready};
    wr_rdy_h <= {wr_rdy_h[1:0], pcie_wr_ast_rx_ready};
    pcie_rd_ast_rx_ready <= pcie_app_nreset_reset_n && (rd_q.size() < 3);
    pcie_wr_ast_rx_ready <= pcie_app_nreset_reset_n && (wr_q.size() < 3);
  end

  // ---------------- read DMA mover (host -> dma_rd_master) ----------------
  int unsigned rd_pair = 0;
  logic [63:0] poison_lo = 64'd0, poison_hi = 64'd0;   // read DMA sources in [lo, hi) fail
  int unsigned rd_poisoned = 0;
  task automatic rd_process(input logic [159:0] d);
    logic [63:0] src, dst;
    int ndw, nbeats, id;
    int starts [$];
    src = d[63:0];
    dst = d[127:64];
    ndw = d[145:128];
    id  = d[153:146];
    nbeats = ndw / 8;
    if (ndw % 8 != 0 || src[4:0] != 0 || dst[4:0] != 0 || ndw == 0)
      fail($sformatf("read descriptor not 32-byte granular: src %h dst %h dw %0d", src, dst, ndw));
    if ((src >> 12) != ((src + 64'(ndw * 4) - 1) >> 12))
      fail($sformatf("read descriptor crosses a 4 KiB host page: src %h dw %0d", src, ndw));
    if (src < poison_hi && src + 64'(ndw * 4) > poison_lo) begin
      // completion error: the mover flushes the descriptor (status done = 0), no data written
      rd_poisoned++;
      repeat (20) @(posedge clk);
      pcie_rd_ast_tx_valid <= 1'b1;
      pcie_rd_ast_tx_data  <= {23'd0, 1'b0, 8'(id)};
      @(posedge clk);
      pcie_rd_ast_tx_valid <= 1'b0;
      return;
    end
    for (int b = 0; b < nbeats; ) begin
      automatic int n = $urandom_range(1, 16);
      if (b + n > nbeats) n = nbeats - b;
      starts.push_back((b << 8) | n);
      b += n;
    end
    for (int g = 0; g < starts.size(); g += 8)
      for (int i = g; i < g + 8 && i < starts.size(); i++) begin
        automatic int j = $urandom_range(i, (g + 7 < starts.size() - 1) ? g + 7 : starts.size() - 1);
        automatic int t = starts[i]; starts[i] = starts[j]; starts[j] = t;
      end
    foreach (starts[k]) begin
      automatic int b0 = starts[k] >> 8, n = starts[k] & 8'hFF;
      for (int i = 0; i < n; i++) begin
        logic [255:0] data;
        for (int w = 0; w < 8; w++) data[32*w +: 32] = hrd(src + 64'((b0 + i) * 32 + 4 * w));
        if ($urandom_range(0, 7) == 0) begin
          pcie_dma_rd_master_write <= 1'b0;
          @(posedge clk);
        end
        pcie_dma_rd_master_write      <= 1'b1;
        pcie_dma_rd_master_address    <= (i == 0) ? dst + 64'(b0 * 32) : 64'hX;
        pcie_dma_rd_master_burstcount <= (i == 0) ? 5'(n) : 5'hX;
        pcie_dma_rd_master_writedata  <= data;
        pcie_dma_rd_master_byteenable <= 32'hFFFF_FFFF;
        @(posedge clk);
        while (pcie_dma_rd_master_waitrequest) @(posedge clk);
        rd_beats++;
      end
      pcie_dma_rd_master_write <= 1'b0;
    end
    pcie_dma_rd_master_write <= 1'b0;
    rd_bytes += ndw * 4;
    @(posedge clk);
    pcie_rd_ast_tx_valid <= 1'b1;
    pcie_rd_ast_tx_data  <= {23'd0, 1'b1, 8'(id)};
    @(posedge clk);
    pcie_rd_ast_tx_valid <= 1'b0;
  endtask
  initial begin : read_mover
    logic [159:0] d0, d1;
    forever begin
      @(posedge clk);
      if (rd_q.size() == 0) continue;
      repeat ($urandom_range(2, 10)) @(posedge clk);
      if (rd_q.size() >= 2 && (rd_pair++ % 4) == 3) begin
        // out-of-order completion: the second descriptor's data and status come first
        d0 = rd_q.pop_front();
        d1 = rd_q.pop_front();
        rd_process(d1);
        rd_process(d0);
      end else begin
        d0 = rd_q.pop_front();
        rd_process(d0);
      end
    end
  end

  // ---------------- write DMA mover (dma_wr_master -> host) ----------------
  typedef struct { logic [63:0] src, dst; int ndw, id, left; } wd_t;
  wd_t         wd_live [$];
  logic [63:0] wr_beat_addr [$];      // Avalon beat address of each returned beat
  initial begin : write_mover_issue
    logic [159:0] d;
    wd_t w;
    forever begin
      @(posedge clk);
      if (wr_q.size() == 0 || wd_live.size() >= 2) continue;
      d = wr_q.pop_front();
      w.src = d[63:0];
      w.dst = d[127:64];
      w.ndw = d[145:128];
      w.id  = d[153:146];
      if (w.ndw == 0) fail("write descriptor with 0 dwords");
      if (w.src[1:0] != 0 || w.dst[1:0] != 0) fail($sformatf("write descriptor not dword aligned %h %h", w.src, w.dst));
      if (w.src[4:0] != w.dst[4:0]) fail($sformatf("write descriptor src %h / dst %h phases differ (shell guarantee)", w.src, w.dst));
      if ((w.dst >> 12) != ((w.dst + 64'(w.ndw * 4) - 1) >> 12)) fail($sformatf("write descriptor crosses a 4 KiB host page: dst %h dw %0d", w.dst, w.ndw));
      // the mover's read pattern (altpcieav_dma_wr_readmem_2): unaligned 1-beat head at the
      // unaligned source address, 16-beat bursts, one remainder burst, 1-beat dword tail
      begin
        logic [63:0] a;
        logic [63:0] b_ra [$];
        int          b_nb [$];
        int rem, nb, tot;
        b_ra.delete();
        b_nb.delete();
        a = w.src;
        rem = w.ndw;
        tot = 0;
        while (rem > 0) begin
          if (a[4:0] != 5'd0) begin
            int hd;
            hd = (32 - a[4:0]) / 4;
            if (hd > rem) hd = rem;
            b_ra.push_back(a); b_nb.push_back(1);
            rem -= hd;
            a = {a[63:5], 5'd0} + 64'd32;
          end else if (rem >= 128) begin
            b_ra.push_back(a); b_nb.push_back(16);
            rem -= 128;
            a += 64'd512;
          end else if (rem >= 8) begin
            nb = rem / 8;
            b_ra.push_back(a); b_nb.push_back(nb);
            rem -= nb * 8;
            a += 64'(32 * nb);
          end else begin
            b_ra.push_back(a); b_nb.push_back(1);
            rem = 0;
          end
        end
        foreach (b_nb[i]) tot += b_nb[i];
        w.left = tot;
        wd_live.push_back(w);
        foreach (b_ra[i])
          for (int k = 0; k < b_nb[i]; k++) wr_beat_addr.push_back({b_ra[i][63:5], 5'd0} + 64'(32 * k));
        foreach (b_ra[i]) begin
          pcie_dma_wr_master_read       <= 1'b1;
          pcie_dma_wr_master_address    <= b_ra[i];
          pcie_dma_wr_master_burstcount <= 5'(b_nb[i]);
          @(posedge clk);
          while (pcie_dma_wr_master_waitrequest) @(posedge clk);
          pcie_dma_wr_master_read <= 1'b0;
          if ($urandom_range(0, 3) == 0) @(posedge clk);
        end
      end
      pcie_dma_wr_master_read <= 1'b0;
    end
  end
  always @(posedge clk) begin : write_mover_data
    pcie_wr_ast_tx_valid <= 1'b0;
    if (pcie_dma_wr_master_readdatavalid) begin
      if (wr_beat_addr.size() == 0 || wd_live.size() == 0) fail("write DMA: unexpected readdatavalid");
      else begin
        automatic logic [63:0] a = wr_beat_addr.pop_front();
        automatic wd_t w = wd_live[0];
        for (int k = 0; k < 8; k++) begin
          automatic logic [63:0] sa = a + 64'(4 * k);
          if (sa >= w.src && sa < w.src + 64'(4 * w.ndw))
            hmem[(w.dst + (sa - w.src)) >> 2] = pcie_dma_wr_master_readdata[32*k +: 32];
        end
        wr_beats++;
        wd_live[0].left--;
        if (wd_live[0].left == 0) begin
          wr_bytes += w.ndw * 4;
          pcie_wr_ast_tx_valid <= 1'b1;
          pcie_wr_ast_tx_data  <= {23'd0, 1'b1, 8'(w.id)};
          void'(wd_live.pop_front());
        end
      end
    end
  end

  // ---------------- TX slave ----------------
  always @(posedge clk) begin
    pcie_txs_waitrequest <= ($urandom_range(0, 2) == 0);
    if (pcie_txs_write && !pcie_txs_waitrequest) begin
      if (pcie_txs_byteenable != 4'hF || !pcie_txs_chipselect) fail("txs write is not a single full dword");
      if (pcie_txs_address[1:0] != 2'd0) fail("txs address not dword aligned");
      hmem[pcie_txs_address >> 2] = pcie_txs_writedata;
      txs_writes++;
    end
    if (pcie_txs_read) fail("txs read");
  end
endmodule

// ============================================================================================
// test bench
// ============================================================================================
module tb_shell;
  import tf_abi_pkg::*;

  logic clk_100 = 1'b0;
  always #5 clk_100 = ~clk_100;
  wire [8:0] led;
  wire [7:0] pcie1_tx;
  wire [0:0] t_ck, t_ckn, t_actn, t_bg, t_cke, t_csn, t_odt, t_rstn, t_par, b_ck, b_ckn, b_actn, b_bg, b_cke, b_csn, b_odt, b_rstn, b_par;
  wire [16:0] t_a, b_a;
  wire [1:0] t_ba, b_ba;
  wire [8:0] t_dqs, t_dqsn, t_dbi, b_dqs, b_dqsn, b_dbi;
  wire [71:0] t_dq, b_dq;

  tf_shell #(.CORE_CLK_HZ(32'd175_000_000)) dut (      // as the build (tf_shell.qsf CORE_CLK_HZ)
    .clk_100(clk_100), .clk_pcie1(1'b0), .pcie1_perstn(1'b1), .pcie1_rx(8'h00), .pcie1_tx(pcie1_tx), .led(led),
    .top_refclk(1'b0), .top_oct_rzqin(1'b0), .top_mem_ck(t_ck), .top_mem_ck_n(t_ckn), .top_mem_a(t_a),
    .top_mem_act_n(t_actn), .top_mem_ba(t_ba), .top_mem_bg(t_bg), .top_mem_cke(t_cke), .top_mem_cs_n(t_csn),
    .top_mem_odt(t_odt), .top_mem_reset_n(t_rstn), .top_mem_par(t_par), .top_mem_alert_n(1'b1),
    .top_mem_dqs(t_dqs), .top_mem_dqs_n(t_dqsn), .top_mem_dq(t_dq), .top_mem_dbi_n(t_dbi),
    .bot_refclk(1'b0), .bot_oct_rzqin(1'b0), .bot_mem_ck(b_ck), .bot_mem_ck_n(b_ckn), .bot_mem_a(b_a),
    .bot_mem_act_n(b_actn), .bot_mem_ba(b_ba), .bot_mem_bg(b_bg), .bot_mem_cke(b_cke), .bot_mem_cs_n(b_csn),
    .bot_mem_odt(b_odt), .bot_mem_reset_n(b_rstn), .bot_mem_par(b_par), .bot_mem_alert_n(1'b1),
    .bot_mem_dqs(b_dqs), .bot_mem_dqs_n(b_dqsn), .bot_mem_dq(b_dq), .bot_mem_dbi_n(b_dbi)
  );

  // ---------------- shorthands ----------------
  `define SYS dut.u_sys
  int checks = 0, fails = 0;
  task automatic check(input bit ok, input string msg);
    checks++;
    if (ok) $display("# ok   %s", msg);
    else begin
      fails++;
      $display("# FAIL %s (t=%0t)", msg, $time);
    end
  endtask
  task automatic wr32(input logic [15:0] a, input logic [31:0] d); `SYS.wr32(a, d); endtask
  task automatic rd32(input logic [15:0] a, output logic [31:0] d); `SYS.rd32(a, d); endtask
  function automatic logic [31:0] hrd(input logic [63:0] a); return `SYS.hrd(a); endfunction
  function automatic void hwr(input logic [63:0] a, input logic [31:0] d); `SYS.hwr(a, d); endfunction

  // host buffer layout (bus addresses)
  // (output windows: OUT + case * 1 MiB, cases < 48 -> below 0x1_0400_0000)
  localparam logic [63:0] RING    = 64'h0000_0001_0F00_0000;
  localparam logic [63:0] HEADWB  = 64'h0000_0001_0F10_0000;
  localparam logic [63:0] STATS   = 64'h0000_0001_0F20_0000;   // per-test status slots
  localparam logic [63:0] WBUF    = 64'h0000_0001_4000_0000;   // weight images for H2D (16 MiB / case)
  localparam logic [63:0] LBUF    = 64'h0000_0001_1000_0000;   // loopback sources
  localparam logic [63:0] LOUT    = 64'h0000_0001_2000_0000;   // loopback destinations
  localparam logic [63:0] ACT     = 64'h0000_0001_0000_0000;   // golden act / out / status
  localparam logic [63:0] OUT     = 64'h0000_0001_0100_0000;
  localparam logic [63:0] STAT    = 64'h0000_0001_0200_0000;
  localparam logic [63:0] CHUNKS  = 64'h0000_0002_0000_0000;   // window-mode chunks (scattered)

  int ring_log2 = 6;
  int unsigned tail = 0;
  int unsigned seq = 100;
  logic [31:0] rv;

  task automatic ring_put(input tf_fpga_desc_t d);
    logic [511:0] v;
    v = d;
    for (int i = 0; i < 16; i++) hwr(RING + 64'(64 * tail) + 64'(4 * i), v[32*i +: 32]);
    tail = (tail + 1) % (1 << ring_log2);
  endtask
  task automatic doorbell();
    wr32(TF_REG_DOORBELL, {TF_DB_TAIL, 12'd0, 16'(tail)});
  endtask
  task automatic wait_seq(input logic [63:0] st, input logic [31:0] s, input int timeout_us, output bit ok);
    int t = 0;
    ok = 1;
    while (hrd(st) !== s) begin
      repeat (256) @(posedge `SYS.clk);
      t++;
      if (t > timeout_us) begin
        ok = 0;
        $display("# timeout waiting for seq %0d at %h (have %h)", s, st, hrd(st));
        return;
      end
    end
  endtask
  function automatic tf_fpga_desc_t mk(input logic [7:0] op, input logic [31:0] s, input logic [63:0] st);
    tf_fpga_desc_t d;
    d = '0;
    d.op = op;
    d.seq_id = s;
    d.host_status_bus_addr = st;
    return d;
  endfunction
  function automatic logic [63:0] slot(input int i);
    return STATS + 64'(16 * i);
  endfunction
  task automatic clear_slot(input logic [63:0] st);
    hwr(st, 32'hFFFF_FFFF); hwr(st + 4, 32'h0); hwr(st + 8, 32'h0); hwr(st + 12, 32'hDEAD_0000);
  endtask

  // ---------------- 576-bit word helpers ----------------
  function automatic logic [575:0] rnd_word(input int seed);
    logic [575:0] w;
    for (int i = 0; i < 18; i++) w[32*i +: 32] = $urandom();
    return w;
  endfunction
  task automatic host_put_word(input logic [63:0] base, input longint unsigned i, input logic [575:0] w);
    for (int k = 0; k < 18; k++) hwr(base + 64'(72 * i) + 64'(4 * k), w[32*k +: 32]);
  endtask
  function automatic logic [575:0] host_get_word(input logic [63:0] base, input longint unsigned i);
    logic [575:0] w;
    for (int k = 0; k < 18; k++) w[32*k +: 32] = hrd(base + 64'(72 * i) + 64'(4 * k));
    return w;
  endfunction

  // ============================================================================================
  // T1: BAR0 contract
  // ============================================================================================
  task automatic t_bar0();
    logic [31:0] a, b;
    $display("# ---- T1 BAR0 contract");
    rd32(TF_REG_SHELL_ID, rv);       check(rv == TF_SHELL_ID, $sformatf("SHELL_ID = %h", rv));
    rd32(TF_REG_CAPS, rv);           check(rv == TF_CAPS, $sformatf("CAPS = %h", rv));
    rd32(TF_REG_CAPS2, rv);          check(rv == 32'd0, $sformatf("CAPS2 = %h", rv));
    rd32(TF_REG_PORT_INDEX, rv);     check(rv == 32'd0, $sformatf("PORT_INDEX = %0d", rv));
    rd32(TF_REG_ID, rv);             check(rv == 32'h5043_4945, $sformatf("ID = %h (driver 1.1 contract)", rv));
    rd32(TF_REG_VERSION, rv);        check(rv == TF_ABI_VERSION, $sformatf("VERSION = %h", rv));
    rd32(TF_REG_CLK_HZ, rv);         check(rv == 32'd175_000_000, $sformatf("CLK_HZ = %0d", rv));
    rd32(TF_REG_ACT_BUF_BYTES, rv);  check(rv == 32'd307200, $sformatf("ACT_BUF_BYTES = %0d", rv));
    rd32(TF_REG_CHUNK_SHIFT, rv);    check(rv == 32'd22, $sformatf("CHUNK_SHIFT = %0d", rv));
    rd32(TF_REG_CHUNK_COUNT, rv);    check(rv == 32'd64, $sformatf("CHUNK_COUNT = %0d", rv));
    rd32(TF_REG_DDR_INFO, rv);       check(rv == 32'h0855_1948, $sformatf("DDR_INFO = %h", rv));
    rd32(TF_REG_DDR_WORDS_CH, rv);   check(rv == 32'd33554432, $sformatf("DDR_WORDS_CH = %0d", rv));
    rd32(TF_REG_DDR_WORD_BYTES, rv); check(rv == 32'd72, $sformatf("DDR_WORD_BYTES = %0d", rv));
    rd32(TF_REG_DDR_CLK_HZ, rv);     check(rv == 32'd266666667, $sformatf("DDR_CLK_HZ = %0d", rv));
    rd32(TF_REG_DDR_STATUS, rv);     check(rv == 32'h0000_0103, $sformatf("DDR_STATUS = %h (both calibrated, ECC off)", rv));
    rd32(TF_REG_STATUS, rv);         check(rv[TF_ST_DDR_READY] && rv[TF_ST_IDLE] && !rv[TF_ST_BUSY], $sformatf("STATUS = %h (DDR ready, idle)", rv));
    wr32(TF_REG_SCRATCH, 32'hA5C3_0F96);
    rd32(TF_REG_SCRATCH, rv);        check(rv == 32'hA5C3_0F96, $sformatf("SCRATCH readback %h", rv));
    wr32(TF_REG_MAP_HASH_LO, 32'hC2F0_6A02); wr32(TF_REG_MAP_HASH_HI, 32'hBF0C_C303);
    rd32(TF_REG_MAP_HASH_LO, a); rd32(TF_REG_MAP_HASH_HI, b);
    check({b, a} == 64'hBF0C_C303_C2F0_6A02, $sformatf("MAP_HASH readback %h%h", b, a));
    wr32(16'h8000, 32'h1234_5678); wr32(16'hFFFC, 32'h9ABC_DEF0);
    rd32(16'h8000, a); rd32(16'hFFFC, b);
    check(a == 32'h1234_5678 && b == 32'h9ABC_DEF0, "scratch RAM 0x8000 / 0xFFFC");
    rd32(TF_REG_TIME_LO, a); rd32(TF_REG_TIME_HI, b);
    rd32(TF_REG_COUNTER, rv);
    check(rv > a, $sformatf("core-clock time base advances (TIME_LO %0d -> COUNTER %0d)", a, rv));
    repeat (3000) @(posedge `SYS.clk);
    rd32(TF_REG_TEMP, rv);
    check(rv[9:0] == 10'd453 && rv[25:16] == 10'd453, $sformatf("TEMP = %h (code 453 latched, raw 453)", rv));
  endtask

  // ============================================================================================
  // ring setup
  // ============================================================================================
  task automatic ring_open(input int log2);
    ring_log2 = log2;
    for (int i = 0; i < 64; i++) begin
      // window chunk i -> scattered 4 MiB buffers (reverse order, 8 MiB apart)
      logic [63:0] ca;
      ca = CHUNKS + 64'(63 - i) * 64'h80_0000;
      wr32(TF_REG_CHUNK_TABLE + 16'(8 * i), ca[31:0]);
      wr32(TF_REG_CHUNK_TABLE + 16'(8 * i) + 16'd4, ca[63:32]);
    end
    wr32(TF_REG_RING_CTRL, 32'd0);
    wr32(TF_REG_RING_BASE_LO, RING[31:0]);
    wr32(TF_REG_RING_BASE_HI, RING[63:32]);
    wr32(TF_REG_RING_SIZE_LOG2, 32'(log2));
    wr32(TF_REG_HEAD_WB_LO, HEADWB[31:0]);
    wr32(TF_REG_HEAD_WB_HI, HEADWB[63:32]);
    wr32(TF_REG_DOORBELL, {TF_DB_RESET, 28'd0});
    wr32(TF_REG_ERR_FLAGS, 32'hFFFF_FFFF);
    wr32(TF_REG_RING_CTRL, 32'd3);
    tail = 0;
  endtask
  function automatic logic [63:0] win_bus(input logic [63:0] off);   // window offset -> bus
    return CHUNKS + 64'(63 - int'((off >> 22) % 64)) * 64'h80_0000 + (off & 64'h3F_FFFF);
  endfunction

  // ============================================================================================
  // T2: NOP round trip
  // ============================================================================================
  task automatic t_nop();
    bit ok;
    tf_fpga_desc_t d;
    logic [31:0] h0, dd0, dd1;
    $display("# ---- T2 OP_NOP doorbell -> TXS completion");
    rd32(TF_REG_DESC_DONE, dd0);
    clear_slot(slot(0));
    hwr(HEADWB, 32'hFFFF_FFFF);
    d = mk(TF_OP_NOP, ++seq, slot(0));
    ring_put(d);
    doorbell();
    wait_seq(slot(0), seq, 50, ok);
    check(ok, "NOP completion record seq_id");
    check(hrd(slot(0) + 12) == 32'd0, $sformatf("NOP err_flags = %h", hrd(slot(0) + 12)));
    check(hrd(slot(0) + 4) > 0 && hrd(slot(0) + 4) < 2000 && hrd(slot(0) + 8) == 0,
          $sformatf("NOP cycles = %0d core cycles", hrd(slot(0) + 4)));
    repeat (64) @(posedge `SYS.clk);
    check(hrd(HEADWB) == 32'(tail), $sformatf("head write-back = %0d (tail %0d)", hrd(HEADWB), tail));
    rd32(TF_REG_RING_HEAD, h0);  check(h0 == 32'(tail), $sformatf("RING_HEAD = %0d", h0));
    rd32(TF_REG_DESC_DONE, dd1); check(dd1 == dd0 + 1, $sformatf("DESC_DONE %0d -> %0d", dd0, dd1));
    rd32(TF_REG_STATUS, rv);     check(rv[TF_ST_IDLE] && rv[TF_ST_RING_ENABLED] && !rv[TF_ST_ERROR], $sformatf("STATUS = %h", rv));
    // window-mode status address (bit 63) through the chunk table
    begin
      logic [63:0] woff, wbus;
      woff = 64'h8000_0000_0000_0000 | 64'h0154_3210;
      wbus = win_bus(woff & 64'h7FFF_FFFF_FFFF_FFFF);
      clear_slot(wbus);
      d = mk(TF_OP_NOP, ++seq, woff);
      ring_put(d);
      doorbell();
      wait_seq(wbus, seq, 50, ok);
      check(ok && hrd(wbus + 12) == 0, $sformatf("NOP with window-mode status address -> bus %h", wbus));
    end
  endtask

  // ============================================================================================
  // T3: H2D -> D2H DDR loopback
  // ============================================================================================
  // dword access through the host window when `w` is set (window offsets are contiguous, bus
  // addresses are not: each 4 MiB chunk maps elsewhere)
  function automatic logic [63:0] wb(input bit w, input logic [63:0] a);
    return w ? win_bus(a) : a;
  endfunction
  task automatic put_w(input bit w, input logic [63:0] base, input longint unsigned i, input logic [575:0] x);
    for (int k = 0; k < 18; k++) hwr(wb(w, base + 64'(72 * i) + 64'(4 * k)), x[32*k +: 32]);
  endtask
  function automatic logic [575:0] get_w(input bit w, input logic [63:0] base, input longint unsigned i);
    logic [575:0] x;
    for (int k = 0; k < 18; k++) x[32*k +: 32] = hrd(wb(w, base + 64'(72 * i) + 64'(4 * k)));
    return x;
  endfunction
  task automatic loop1(input int idx, input int c0, input int c1, input int a0, input int a1,
                       input logic [63:0] src, input logic [63:0] dst, input bit window);
    tf_fpga_desc_t d;
    bit ok1, ok2;
    int bad;
    logic [63:0] s_bus, d_bus;
    longint unsigned nw;
    nw = c0 + c1;
    for (longint unsigned i = 0; i < nw; i++) put_w(window, src, i, rnd_word(int'(i)));
    // guard dwords around the destination
    hwr(wb(window, dst - 4), 32'h6A6A_6A6A);
    hwr(wb(window, dst + 64'(72 * nw)), 32'h5B5B_5B5B);
    for (longint unsigned i = 0; i < 18 * nw; i++) hwr(wb(window, dst + 64'(4 * i)), 32'hCDCD_CDCD);
    clear_slot(slot(2 * idx)); clear_slot(slot(2 * idx + 1));
    d = mk(TF_OP_DMA_H2D_DDR, ++seq, slot(2 * idx));
    d.ch0_word_addr = a0; d.ch1_word_addr = a1; d.ch0_word_count = c0; d.ch1_word_count = c1;
    d.host_act_bus_addr = window ? (src | 64'h8000_0000_0000_0000) : src;
    d.flags[TF_FL_NO_STATUS] = (idx % 2 == 1);
    ring_put(d);
    d = mk(TF_OP_DMA_D2H_DDR, ++seq, slot(2 * idx + 1));
    d.ch0_word_addr = a0; d.ch1_word_addr = a1; d.ch0_word_count = c0; d.ch1_word_count = c1;
    d.host_out_bus_addr = window ? (dst | 64'h8000_0000_0000_0000) : dst;
    ring_put(d);
    doorbell();
    wait_seq(slot(2 * idx + 1), seq, 4000, ok2);
    if (idx % 2 == 0) begin
      ok1 = (hrd(slot(2 * idx)) == seq - 1) && (hrd(slot(2 * idx) + 12) == 0);
    end else ok1 = (hrd(slot(2 * idx)) == 32'hFFFF_FFFF);   // FL_NO_STATUS: slot untouched
    bad = 0;
    for (longint unsigned i = 0; i < nw; i++) if (get_w(window, dst, i) !== get_w(window, src, i)) bad++;
    // DDR content by channel
    for (int i = 0; i < c0; i++) if (`SYS.u_e0.mem[a0 + i] !== get_w(window, src, i)) bad++;
    for (int i = 0; i < c1; i++) if (`SYS.u_e1.mem[a1 + i] !== get_w(window, src, c0 + i)) bad++;
    check(ok1 && ok2 && bad == 0 && hrd(slot(2 * idx + 1) + 12) == 0 && hrd(wb(window, dst - 4)) == 32'h6A6A_6A6A
          && hrd(wb(window, dst + 64'(72 * nw))) == 32'h5B5B_5B5B,
          $sformatf("loopback c0=%0d c1=%0d a0=%0d a1=%0d src=%h dst=%h%s: %0d bad words, H2D/D2H cycles %0d / %0d",
                    c0, c1, a0, a1, src, dst, window ? " (window)" : "", bad, hrd(slot(2 * idx) + 4), hrd(slot(2 * idx + 1) + 4)));
  endtask
  task automatic t_loopback();
    $display("# ---- T3 OP_DMA_H2D_DDR -> OP_DMA_D2H_DDR loopback (both channels)");
    loop1(0, 1, 0, 0, 0, LBUF, LOUT, 0);
    loop1(1, 0, 1, 0, 7, LBUF + 64'h1000, LOUT + 64'h1000, 0);
    loop1(2, 5, 3, 100, 200, LBUF + 64'h2000, LOUT + 64'h2004, 0);           // dword-offset destination
    loop1(3, 7, 11, 1001, 3, LBUF + 64'h3020, LOUT + 64'h3F9C, 0);          // crosses a host page
    loop1(4, 100, 37, 33554432 - 100, 33554432 - 37, LBUF + 64'h4000, LOUT + 64'h4008, 0); // top of DDR
    loop1(5, 513, 1029, 4096, 12345, LBUF + 64'h10000, LOUT + 64'h10000, 0);
    loop1(6, 63, 65, 77, 99, 64'h0000_0000_0FFF_E000, 64'h0000_0000_013F_F000, 1); // window: chunk 63 -> 0, 4 -> 5
    loop1(7, 2049, 2050, 500000, 700000, LBUF + 64'h40000, LOUT + 64'h4000C, 0);
  endtask

  // ============================================================================================
  // T4: golden vectors (single doorbell: H2D weights + GEMM)
  // ============================================================================================
  string vdir, only;
  logic [575:0] wtmp [$];
  logic [31:0]  ref_w [], exa_w [];
  typedef struct { string name; int B; string fmt; real rel_l2, rel_ex; int bit_ex, words, tk_m, tk_t; int err;
                   longint cyc_gemm, cyc_h2d, cyc_core; bit pass; } gres_t;
  gres_t gres [$];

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

  int gcase = 0;
  // rep > 1: B = bsel * rep by repeating the activation rows (outputs repeat per token)
  task automatic t_golden_case(input string name, input int bsel, input int stride_extra, input int rep = 1);
    string pfx;
    tf_fpga_desc_t gd, hd;
    logic [511:0] dv;
    int nw0, nw1, nact, nref, fd, words, bad_bits;
    int unsigned a0, a1;
    logic [63:0] wsrc, act, out, st, sth;
    bit ok, tk;
    gres_t r;
    real se, sr, sex;
    int row_dw, stride, k2;
    pfx = $sformatf("%s/%s_B%0d", vdir, name, bsel);
    // weights: Ch0 words then Ch1 words, one H2D descriptor
    a0 = 1000 + 9973 * gcase;            // relocated, odd addresses
    a1 = 2000 + 7919 * gcase;
    wsrc = WBUF + 64'(gcase) * 64'h100_0000;
    load_words({pfx, "_ch0.hex"}, nw0);
    for (int i = 0; i < nw0; i++) host_put_word(wsrc, i, wtmp[i]);
    load_words({pfx, "_ch1.hex"}, nw1);
    for (int i = 0; i < nw1; i++) host_put_word(wsrc, nw0 + i, wtmp[i]);
    // activations at a per-case address
    act = ACT + 64'(gcase) * 64'h4_0000;
    fd = $fopen({pfx, "_act.hex"}, "r");
    nact = 0;
    begin
      logic [255:0] b;
      logic [255:0] ab [$];
      while ($fscanf(fd, "%h", b) == 1) ab.push_back(b);
      for (int r = 0; r < rep; r++)
        foreach (ab[i]) begin
          for (int k = 0; k < 8; k++) hwr(act + 64'(32 * nact) + 64'(4 * k), ab[i][32*k +: 32]);
          nact++;
        end
    end
    $fclose(fd);
    load_u32({pfx, "_out_ref.hex"}, ref_w, nref);
    load_u32({pfx, "_out_exact.hex"}, exa_w, nref);
    if (rep > 1) begin
      logic [31:0] r1 [], e1 [];
      r1 = ref_w; e1 = exa_w;
      ref_w = new[nref * rep]; exa_w = new[nref * rep];
      for (int r = 0; r < rep; r++)
        for (int i = 0; i < nref; i++) begin ref_w[r * nref + i] = r1[i]; exa_w[r * nref + i] = e1[i]; end
      nref = nref * rep;
      bsel = bsel * rep;
    end
    fd = $fopen({pfx, "_desc.hex"}, "r");
    void'($fscanf(fd, "%h", dv));
    $fclose(fd);
    gd = tf_fpga_desc_t'(dv);
    gd.batch_b = 16'(bsel);
    tk = gd.flags[TF_FL_TOPK];
    // output geometry; strided rows for the non-LM_HEAD cases when requested
    row_dw = tk ? 2 * gd.aux16 : (gd.flags[TF_FL_FUSED_FFN] ? 2048 : 2 * gd.rows_per_ch);
    stride = (stride_extra != 0 && gd.op != TF_OP_LM_HEAD_Q6K) ? 4 * row_dw + stride_extra : 4 * row_dw;
    out = OUT + 64'(gcase) * 64'h10_0000 + 64'((gcase % 8) * 4);         // dword-offset destinations
    for (int t = 0; t < bsel; t++)
      for (int i = -1; i <= row_dw; i++) hwr(out + 64'(t * stride) + 64'(4 * i), 32'hEEEE_EEEE);
    st  = slot(64 + 2 * gcase);
    sth = slot(64 + 2 * gcase + 1);
    clear_slot(st); clear_slot(sth);
    // ring: H2D weights, then the GEMM
    hd = mk(TF_OP_DMA_H2D_DDR, ++seq, sth);
    hd.ch0_word_addr = a0; hd.ch1_word_addr = a1; hd.ch0_word_count = nw0; hd.ch1_word_count = nw1;
    hd.host_act_bus_addr = wsrc;
    ring_put(hd);
    gd.seq_id = ++seq;
    gd.ch0_word_addr = a0; gd.ch1_word_addr = a1;
    gd.host_act_bus_addr = act;
    gd.host_out_bus_addr = out;
    gd.host_status_bus_addr = st;
    if (stride != 4 * row_dw) gd.aux32 = stride;
    ring_put(gd);
    doorbell();
    wait_seq(st, seq, 20000, ok);
    // compare
    r.name = name; r.B = bsel; r.words = nref;
    r.err = hrd(st + 12);
    r.cyc_gemm = hrd(st + 4);
    r.cyc_h2d = hrd(sth + 4);
    rd32(16'h00C8, rv);
    r.cyc_core = rv;
    se = 0; sr = 0; sex = 0; r.bit_ex = 0; r.tk_m = 0; r.tk_t = 0; bad_bits = 0;
    k2 = 2 * gd.aux16;
    for (int i = 0; i < nref; i++) begin
      int t, j;
      logic [31:0] g;
      real a, b, c;
      t = i / row_dw; j = i % row_dw;
      g = hrd(out + 64'(t * stride) + 64'(4 * j));
      if (g == exa_w[i]) r.bit_ex++;
      if (tk && (i % 2 == 1)) begin
        r.tk_t++;
        for (int q = (i / k2) * k2 + 1; q < (i / k2 + 1) * k2; q += 2)
          if (hrd(out + 64'(4 * q)) == ref_w[i]) begin r.tk_m++; break; end
        continue;
      end
      a = $bitstoshortreal(g); b = $bitstoshortreal(ref_w[i]); c = $bitstoshortreal(exa_w[i]);
      se += (a - b) * (a - b); sex += (a - c) * (a - c); sr += b * b;
    end
    // guard dwords: before the output, after it, and around every strided row
    for (int t = 0; t < bsel; t++) begin
      if ((t == 0 || stride != 4 * row_dw) && hrd(out + 64'(t * stride) - 4) != 32'hEEEE_EEEE) bad_bits++;
      if ((t == bsel - 1 || stride != 4 * row_dw) && hrd(out + 64'(t * stride) + 64'(4 * row_dw)) != 32'hEEEE_EEEE) bad_bits++;
    end
    r.rel_l2 = (sr > 0) ? $sqrt(se / sr) : $sqrt(se);
    r.rel_ex = (sr > 0) ? $sqrt(sex / sr) : $sqrt(sex);
    case (gd.op)
      TF_OP_GEMM_PTQ1:       r.fmt = gd.flags[TF_FL_FUSED_FFN] ? "PTQ1_0 FFN" : "PTQ1_0";
      TF_OP_GEMM_Q4K:        r.fmt = "Q4_K";
      TF_OP_GEMM_Q6K:        r.fmt = "Q6_K";
      TF_OP_GEMM_BF16_FOR32: r.fmt = "BF16_FOR32";
      TF_OP_GEMM_BF16_RAW:   r.fmt = "BF16_RAW";
      TF_OP_GEMM_F32:        r.fmt = "F32";
      TF_OP_LM_HEAD_Q6K:     r.fmt = "LM_HEAD TopK";
      default:               r.fmt = "?";
    endcase
    r.pass = ok && (r.err == 0) && (hrd(sth) == seq - 1) && (hrd(sth + 12) == 0) && (r.bit_ex == nref) &&
             (r.rel_l2 <= ((name == "ptq1_ffn_l0") ? 1e-3 : 1e-4)) && (!tk || r.tk_m == r.tk_t) && (bad_bits == 0);
    $display("%-26s B=%-2d %-12s relL2(M3)=%9.3e relL2(exact)=%9.3e bitexact %0d/%0d topk %0d/%0d guards %0d err=%h cyc gemm %0d core %0d h2d %0d stride %0d %s",
             name, bsel, r.fmt, r.rel_l2, r.rel_ex, r.bit_ex, nref, r.tk_m, r.tk_t, bad_bits, r.err, r.cyc_gemm, r.cyc_core,
             r.cyc_h2d, stride, r.pass ? "PASS" : "FAIL");
    checks++;
    if (!r.pass) fails++;
    gres.push_back(r);
    gcase++;
  endtask
  string cases [13] = '{"ptq1_gate_l0", "ptq1_up_l0", "ptq1_down_l0", "ptq1_ffn_l0", "q4k_attn_q_l3", "q4k_ssm_out_l0",
                        "q6k_qkv_gate_l0", "q6k_attn_v_l3", "bf16for32_hc_attn_down_l0", "bf16for32_idx_q_l3",
                        "bf16raw_hc_attn_down_l0", "f32_router_l3", "lm_head_q6k"};
  int bs [3] = '{1, 4, 16};
  task automatic t_golden();
    $display("# ---- T4 golden vectors through the full shell (H2D weights + GEMM, one doorbell each)");
    foreach (bs[j]) foreach (cases[i]) begin
      string pfx;
      pfx = $sformatf("%s_B%0d", cases[i], bs[j]);
      if (only != "" && only != pfx && only != cases[i]) continue;
      t_golden_case(cases[i], bs[j], 0);
    end
    if (only == "") begin
      // strided output rows (aux32): dword-misaligned row stride
      t_golden_case("f32_router_l3", 4, 36);
      t_golden_case("q4k_attn_q_l3", 16, 4);
      t_golden_case("ptq1_ffn_l0", 4, 4096 + 12);
      // B = 64 (16 four-token tiles; exercises the NT width fix on the real data path)
      t_golden_case("lm_head_q6k", 16, 0, 4);
      t_golden_case("q4k_attn_q_l3", 16, 0, 4);
    end
  endtask

  // ============================================================================================
  // T5: error paths
  // ============================================================================================
  task automatic t_errors();
    tf_fpga_desc_t d;
    bit ok;
    logic [31:0] ef, es;
    $display("# ---- T5 error paths");
    wr32(TF_REG_ERR_FLAGS, 32'hFFFF_FFFF);
    // bad op
    clear_slot(slot(200));
    d = mk(8'h55, ++seq, slot(200));
    ring_put(d); doorbell(); wait_seq(slot(200), seq, 50, ok);
    check(ok && hrd(slot(200) + 12) == ((1 << TF_ERR_BAD_OP) | (1 << TF_ERR_ANY)), $sformatf("bad op -> err %h", hrd(slot(200) + 12)));
    rd32(TF_REG_ERR_SEQ, es); check(es == seq, $sformatf("ERR_SEQ = %0d", es));
    // DDR range overflow
    clear_slot(slot(201));
    d = mk(TF_OP_DMA_H2D_DDR, ++seq, slot(201));
    d.ch0_word_addr = 33554430; d.ch0_word_count = 3; d.host_act_bus_addr = LBUF;
    ring_put(d); doorbell(); wait_seq(slot(201), seq, 50, ok);
    check(ok && hrd(slot(201) + 12) == ((1 << TF_ERR_BAD_ADDR) | (1 << TF_ERR_ANY)), $sformatf("DDR range overflow -> err %h", hrd(slot(201) + 12)));
    // misaligned H2D source
    clear_slot(slot(202));
    d = mk(TF_OP_DMA_H2D_DDR, ++seq, slot(202));
    d.ch0_word_count = 1; d.host_act_bus_addr = LBUF + 8;
    ring_put(d); doorbell(); wait_seq(slot(202), seq, 50, ok);
    check(ok && hrd(slot(202) + 12) == ((1 << TF_ERR_BAD_ADDR) | (1 << TF_ERR_ANY)), $sformatf("misaligned H2D source -> err %h", hrd(slot(202) + 12)));
    // core validation error (B = 0) with activations dropped, then a good op in the same batch
    clear_slot(slot(203)); clear_slot(slot(204));
    d = mk(TF_OP_GEMM_F32, ++seq, slot(203));
    d.act_fmt = TF_ACT_F32; d.batch_b = 0; d.cols_k = 2048; d.rows_per_ch = 16; d.ch0_word_count = 1824; d.ch1_word_count = 1824;
    d.host_act_bus_addr = ACT; d.host_out_bus_addr = OUT + 64'h80_0000;
    ring_put(d);
    d = mk(TF_OP_GEMM_Q6K, ++seq, slot(204));       // wrong act_fmt -> core BAD_OP, 0 act beats
    d.act_fmt = TF_ACT_F32; d.batch_b = 2; d.cols_k = 2048; d.rows_per_ch = 16; d.ch0_word_count = 420; d.ch1_word_count = 420;
    d.host_act_bus_addr = ACT; d.host_out_bus_addr = OUT + 64'h80_0000;
    ring_put(d);
    doorbell(); wait_seq(slot(204), seq, 200, ok);
    check(ok && hrd(slot(203)) == seq - 1 && hrd(slot(203) + 12) == ((1 << TF_ERR_BAD_SHAPE) | (1 << TF_ERR_ANY)),
          $sformatf("core BAD_SHAPE (B = 0) -> err %h", hrd(slot(203) + 12)));
    check(hrd(slot(204) + 12) == ((1 << TF_ERR_BAD_OP) | (1 << TF_ERR_ANY)), $sformatf("core BAD_OP (act_fmt) -> err %h", hrd(slot(204) + 12)));
    rd32(TF_REG_ERR_FLAGS, ef);
    check(ef == ((1 << TF_ERR_BAD_OP) | (1 << TF_ERR_BAD_ADDR) | (1 << TF_ERR_BAD_SHAPE) | (1 << TF_ERR_ANY)), $sformatf("ERR_FLAGS sticky union = %h", ef));
    rd32(TF_REG_STATUS, rv); check(rv[TF_ST_ERROR], "STATUS.error set");
    wr32(TF_REG_ERR_FLAGS, 32'hFFFF_FFFF);
    rd32(TF_REG_ERR_FLAGS, ef); check(ef == 0, "ERR_FLAGS write-1-to-clear");
    // a GEMM with activations whose descriptor the core rejects after the shell fetched them
    // (B = 64, K = 8192, F32 -> too many activation lines): the shell must drop 65,536 beats
    clear_slot(slot(205));
    d = mk(TF_OP_GEMM_F32, ++seq, slot(205));
    d.act_fmt = TF_ACT_F32; d.batch_b = 64; d.cols_k = 8192; d.rows_per_ch = 4; d.ch0_word_count = 1824; d.ch1_word_count = 1824;
    d.host_act_bus_addr = 64'h0000_0001_3000_0000; d.host_out_bus_addr = OUT + 64'h80_0000;
    ring_put(d); doorbell(); wait_seq(slot(205), seq, 4000, ok);
    check(ok && (hrd(slot(205) + 12) & (1 << TF_ERR_BAD_SHAPE)) != 0, $sformatf("2 MiB activations of a rejected descriptor dropped, err %h", hrd(slot(205) + 12)));
    wr32(TF_REG_ERR_FLAGS, 32'hFFFF_FFFF);
  endtask

  // ============================================================================================
  // T7: ring disable / RESET recovery / PCIe read errors
  // ============================================================================================
  task automatic t_reset();
    tf_fpga_desc_t d;
    bit ok;
    logic [31:0] h, ef;
    $display("# ---- T7 ring disable, DOORBELL RESET recovery, PCIe read errors");
    ring_open(6);
    // a long H2D op, then two NOPs; disable the ring while the H2D op is in flight
    clear_slot(slot(230)); clear_slot(slot(231)); clear_slot(slot(232)); clear_slot(slot(233));
    d = mk(TF_OP_DMA_H2D_DDR, ++seq, slot(230));
    d.ch0_word_addr = 9000; d.ch0_word_count = 6000; d.host_act_bus_addr = LBUF;
    ring_put(d);
    d = mk(TF_OP_NOP, ++seq, slot(231)); ring_put(d);
    d = mk(TF_OP_NOP, ++seq, slot(232)); ring_put(d);
    doorbell();
    repeat (300) @(posedge `SYS.clk);
    wr32(TF_REG_RING_CTRL, 32'd0);
    wait_seq(slot(230), seq - 2, 2000, ok);
    repeat (2000) @(posedge `SYS.clk);
    check(ok && hrd(slot(231)) == 32'hFFFF_FFFF && hrd(slot(232)) == 32'hFFFF_FFFF,
          "ring disabled mid-batch: in-flight op completes, prefetched NOPs are not executed");
    rd32(TF_REG_RING_HEAD, h);
    check(h == 32'(tail), $sformatf("RING_HEAD (fetch index) = %0d", h));
    wr32(TF_REG_DOORBELL, {TF_DB_RESET, 28'd0});
    repeat (20) @(posedge `SYS.clk);
    rd32(TF_REG_RING_HEAD, h);
    rd32(TF_REG_STATUS, rv);
    check(h == 0 && !rv[TF_ST_BUSY], $sformatf("RESET with queued descriptors: head %0d, STATUS %h", h, rv));
    tail = 0;
    wr32(TF_REG_RING_CTRL, 32'd3);
    d = mk(TF_OP_NOP, ++seq, slot(233)); ring_put(d); doorbell();
    wait_seq(slot(233), seq, 50, ok);
    check(ok && hrd(slot(231)) == 32'hFFFF_FFFF && hrd(slot(232)) == 32'hFFFF_FFFF,
          "after RESET: new NOP completes, dropped NOPs never ran");
    // descriptor-fetch read error -> ring halts (no record), RESET recovers
    wr32(TF_REG_ERR_FLAGS, 32'hFFFF_FFFF);
    clear_slot(slot(234)); clear_slot(slot(235));
    `SYS.poison_lo = RING + 64'(64 * tail);
    `SYS.poison_hi = RING + 64'(64 * tail) + 64'd64;
    d = mk(TF_OP_NOP, ++seq, slot(234)); ring_put(d); doorbell();
    repeat (3000) @(posedge `SYS.clk);
    rd32(TF_REG_ERR_FLAGS, ef);
    rd32(TF_REG_STATUS, rv);
    check(hrd(slot(234)) == 32'hFFFF_FFFF && ef == ((1 << TF_ERR_PCIE_READ) | (1 << TF_ERR_ANY)) && rv[TF_ST_ERROR],
          $sformatf("descriptor fetch error: no record, ERR_FLAGS %h, STATUS %h", ef, rv));
    `SYS.poison_lo = 0; `SYS.poison_hi = 0;
    d = mk(TF_OP_NOP, ++seq, slot(235)); ring_put(d); doorbell();
    repeat (3000) @(posedge `SYS.clk);
    check(hrd(slot(235)) == 32'hFFFF_FFFF, "ring halted after the fetch error (later doorbell ignored)");
    wr32(TF_REG_DOORBELL, {TF_DB_RESET, 28'd0});
    wr32(TF_REG_ERR_FLAGS, 32'hFFFF_FFFF);
    tail = 0;
    d = mk(TF_OP_NOP, ++seq, slot(235)); ring_put(d); doorbell();
    wait_seq(slot(235), seq, 50, ok);
    if (!ok) $display("  [dbg] halt=%0d rst_pend=%0d fetch=%0d tail=%0d pf_busy=%0d pf_left=%0d pf_n=%0d df_empty=%0d ex=%0d ring_en=%0d tg_cnt=%0d dh_half=%0d",
                      dut.u_ring.ring_halt, dut.u_ring.rst_pend, dut.u_ring.fetch_idx, dut.u_ring.tail, dut.u_ring.pf_busy,
                      dut.u_ring.pf_left, dut.u_ring.pf_n, dut.u_ring.df_empty, dut.u_ring.ex, dut.u_ring.ring_ctrl, dut.u_ring.tg_cnt,
                      dut.u_ring.dh_half);
    check(ok && hrd(slot(235) + 12) == 0, "RESET recovers a halted ring");
    // DMA source read error -> ERR_PCIE_READ in the record, ring keeps running
    clear_slot(slot(236));
    `SYS.poison_lo = LBUF + 64'h80_0000; `SYS.poison_hi = LBUF + 64'h80_0100;
    d = mk(TF_OP_DMA_H2D_DDR, ++seq, slot(236));
    d.ch1_word_addr = 77; d.ch1_word_count = 100; d.host_act_bus_addr = LBUF + 64'h80_0000;
    ring_put(d); doorbell();
    wait_seq(slot(236), seq, 200, ok);
    check(ok && hrd(slot(236) + 12) == ((1 << TF_ERR_PCIE_READ) | (1 << TF_ERR_ANY)),
          $sformatf("H2D source read error -> err %h (%0d poisoned descriptors)", hrd(slot(236) + 12), `SYS.rd_poisoned));
    `SYS.poison_lo = 0; `SYS.poison_hi = 0;
    wr32(TF_REG_ERR_FLAGS, 32'hFFFF_FFFF);
  endtask

  // ============================================================================================
  // T6: ring wrap-around with batched FL_NO_STATUS descriptors
  // ============================================================================================
  task automatic t_wrap();
    tf_fpga_desc_t d;
    bit ok;
    logic [31:0] dd0, dd1;
    $display("# ---- T6 ring wrap (16 entries), batches of 5 / 9 / 11 / 15 NOPs");
    ring_open(4);
    rd32(TF_REG_DESC_DONE, dd0);
    for (int b = 0; b < 4; b++) begin
      int n;
      n = (b == 0) ? 5 : (b == 1) ? 9 : (b == 2) ? 11 : 15;
      for (int i = 0; i < n; i++) begin
        d = mk(TF_OP_NOP, ++seq, slot(220));
        d.flags[TF_FL_NO_STATUS] = (i != n - 1);
        ring_put(d);
      end
      clear_slot(slot(220));
      doorbell();
      wait_seq(slot(220), seq, 200, ok);
      check(ok && hrd(slot(220) + 12) == 0, $sformatf("batch of %0d NOPs across the ring end (tail %0d)", n, tail));
    end
    rd32(TF_REG_DESC_DONE, dd1);
    check(dd1 - dd0 == 40, $sformatf("DESC_DONE advanced by %0d", dd1 - dd0));
  endtask

  // ---------------- debug monitor (+MON=<pcie cycles>) ----------------
  int unsigned mon = 0, mcyc = 0;
  initial if (!$value$plusargs("MON=%d", mon)) mon = 0;
  always @(posedge `SYS.clk) begin
    mcyc <= mcyc + 1;
    if (mon != 0 && (mcyc % mon) == 0 && int'(dut.u_ring.ex) != 0)
      $display("  [mon] t=%0t ex=%0d r0=%0d r1=%0d l0=%0d gb2 act=%0d fill=%0d left=%0d | pk st=%0d beat=%0d rel=%0d room=%0d sg=%0d iss=%0d ret=%0d di=%0d | d2h v/r=%0d/%0d | p0 own=%0d cr=%0d pend=%0d lvl=%0d dcv=%0d rv=%0d | p1 own=%0d cr=%0d pend=%0d lvl=%0d dcv=%0d | model wq=%0d live=%0d",
               $time, dut.u_ring.ex, dut.u_ring.r0_left, dut.u_ring.r1_left, dut.u_ring.l0, dut.u_ring.u_gb2.act,
               dut.u_ring.u_gb2.fill, dut.u_ring.u_gb2.left,
               dut.u_ring.u_dma.p_st, dut.u_ring.u_dma.p_beat, dut.u_ring.u_dma.d_rel, dut.u_ring.u_dma.p_room,
               dut.u_ring.u_dma.sg_cnt, dut.u_ring.u_dma.d_issued, dut.u_ring.u_dma.d_retired, dut.u_ring.u_dma.di_st,
               dut.u_ring.d2h_in_valid, dut.u_ring.d2h_in_ready,
               dut.u_ddr0.own_dma, dut.u_ddr0.rd_credit, dut.u_ddr0.dma_rd_pend, dut.u_ddr0.ret_lvl, dut.u_ddr0.dc_v, dut.u_ddr0.d_r_valid,
               dut.u_ddr1.own_dma, dut.u_ddr1.rd_credit, dut.u_ddr1.dma_rd_pend, dut.u_ddr1.ret_lvl, dut.u_ddr1.dc_v,
               `SYS.wr_q.size(), `SYS.wd_live.size());
    if (mon != 0 && (mcyc % mon) == 0 && int'(dut.u_ring.ex) != 0)
      $display("  [mon2] wrm rd=%0d wait=%0d used=%0d rem=%0d rdv=%0d | beats_q=%0d live0.left=%0d wr_beats=%0d",
               `SYS.pcie_dma_wr_master_read, `SYS.pcie_dma_wr_master_waitrequest, dut.u_ring.u_dma.wc_used,
               dut.u_ring.u_dma.wb_rem, `SYS.pcie_dma_wr_master_readdatavalid, `SYS.wr_beat_addr.size(),
               (`SYS.wd_live.size() != 0) ? `SYS.wd_live[0].left : -1, `SYS.wr_beats);
  end

  // ============================================================================================
  // main
  // ============================================================================================
  initial begin
    bit skip_gold;
    if (!$value$plusargs("VEC=%s", vdir)) vdir = "E:/Projects/TritFabric/runs/fpga-golden/vectors/compact";
    if (!$value$plusargs("ONLY=%s", only)) only = "";
    skip_gold = $test$plusargs("NOGOLD");
    // wait for the datapath to come out of reset
    repeat (20) @(posedge clk_100);
    do begin
      repeat (50) @(posedge clk_100);
      rd32(TF_REG_STATUS, rv);
    end while (!rv[TF_ST_DDR_READY]);
    $display("# datapath ready at %0t", $time);
    if (only == "") t_bar0();
    ring_open(6);
    if (only == "") begin
      t_nop();
      t_loopback();
    end
    if (!skip_gold) t_golden();
    if (only == "") begin
      t_errors();
      t_wrap();
      t_reset();
    end
    repeat (100) @(posedge clk_100);
    fails += `SYS.errors + `SYS.u_e0.errors + `SYS.u_e1.errors;
    $display("");
    $display("==========================================================================================================");
    if (gres.size() != 0) begin
      automatic int np = 0;
      $display("| %-26s | %-2s | %-12s | %-9s | %-11s | %-7s | %-8s | %-8s | %-4s |", "case", "B", "format", "rel L2", "bit-exact", "Top-K", "cyc gemm", "cyc core", "gate");
      foreach (gres[i]) begin
        if (gres[i].pass) np++;
        $display("| %-26s | %-2d | %-12s | %9.2e | %5d/%-5d | %3d/%-3d | %8d | %8d | %-4s |", gres[i].name, gres[i].B, gres[i].fmt,
                 gres[i].rel_l2, gres[i].bit_ex, gres[i].words, gres[i].tk_m, gres[i].tk_t, gres[i].cyc_gemm, gres[i].cyc_core,
                 gres[i].pass ? "PASS" : "FAIL");
      end
      $display("GOLDEN VECTORS THROUGH THE SHELL: %0d / %0d PASS", np, gres.size());
    end
    $display("model: read desc %0d (%0d B), write desc %0d (%0d B), TXS writes %0d, BAR0 ops %0d, EMIF0 r/w %0d/%0d, EMIF1 r/w %0d/%0d",
             `SYS.rd_desc_n, `SYS.rd_bytes, `SYS.wr_desc_n, `SYS.wr_bytes, `SYS.txs_writes, `SYS.bar_ops,
             `SYS.u_e0.reads, `SYS.u_e0.writes, `SYS.u_e1.reads, `SYS.u_e1.writes);
    $display("SHELL TB: %0d checks, %0d failures -> %s", checks, fails, (fails == 0) ? "PASS" : "FAIL");
    $finish;
  end
  initial begin
    int unsigned lim;
    if (!$value$plusargs("TIMEOUT_US=%d", lim)) lim = 60000;
    #(lim * 1000.0);
    $display("# FATAL global timeout");
    $display("SHELL TB: FAIL (timeout)");
    $finish;
  end
endmodule

`default_nettype wire
