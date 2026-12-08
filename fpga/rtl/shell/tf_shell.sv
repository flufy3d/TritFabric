// TritFabric WP-2.2b - flat Arria 10 shell for the Microsoft 1768 (PCB M1003380-005),
// Quartus Prime Pro 25.1, single static bitstream (no partial reconfiguration).
//
// Board structure, pinout and the Platform Designer IP parameters come from the shells proven on
// this card: MS-FPGA1768-Hardware-Lab projects/05_ddr4 (2 x 72-bit DDR4-2133 EMIF, ECC off,
// calibrated) + projects/07_dma (PCIe Gen3 x8 Avalon-MM DMA, external descriptor controller,
// 7.1 GB/s / direction) as merged by E:\Projects\SRU\board\shell (sru_shell.sv). Changes from
// sru_shell: no PR controller / freeze / PR region, no 50 MHz clock, no core register window;
// BAR0 0x0000..0x7FFF is the TritFabric register file (tf_pcie_poll_ring), 0x8000..0xFFFF the
// 32 KiB scratch RAM; the IOPLL makes clk_core for tf_matrix_core.
//
// Clock domains
//   clk_100   AP20 board oscillator: power-on pulses, temperature sensor, LEDs, datapath reset
//   clk_pcie  PCIe hard-IP core clock (2.5 x refclk: 255.0 MHz measured on the ASUS X99-E host,
//             constrained at 256 MHz): BAR0 registers, descriptor ring, DMA engine
//   clk_core  IOPLL (CORE_CLK_HZ): tf_matrix_core
//   e0_clk / e1_clk  EMIF top (Ch0) / bottom (Ch1) user clocks, 266.667 MHz: tf_ddr_port,
//             tf_matrix_core streamer channel side
// LEDs: [0] Ch0 cal pass [1] Ch1 cal pass [2] any cal fail [3] 1 Hz heartbeat [4] PCIe app reset
//       released [5] IOPLL locked [6] ring enabled [7] ring busy [8] sticky error.

`default_nettype none

module tf_shell #(
  parameter logic [31:0] CORE_CLK_HZ = 32'd200_000_000
) (
  input  wire          clk_100,        // AP20, board 100 MHz
  input  wire          clk_pcie1,      // AN29/AN28, PCIe #1 reference clock
  input  wire          pcie1_perstn,   // AW16
  input  wire [7:0]    pcie1_rx,
  output wire [7:0]    pcie1_tx,
  output wire [8:0]    led,
  // DDR4 top (Ch0; U7-U11), reference clock J3
  input  wire          top_refclk,
  input  wire          top_oct_rzqin,
  output wire [0:0]    top_mem_ck,
  output wire [0:0]    top_mem_ck_n,
  output wire [16:0]   top_mem_a,
  output wire [0:0]    top_mem_act_n,
  output wire [1:0]    top_mem_ba,
  output wire [0:0]    top_mem_bg,
  output wire [0:0]    top_mem_cke,
  output wire [0:0]    top_mem_cs_n,
  output wire [0:0]    top_mem_odt,
  output wire [0:0]    top_mem_reset_n,
  output wire [0:0]    top_mem_par,
  input  wire [0:0]    top_mem_alert_n,
  inout  wire [8:0]    top_mem_dqs,
  inout  wire [8:0]    top_mem_dqs_n,
  inout  wire [71:0]   top_mem_dq,
  inout  wire [8:0]    top_mem_dbi_n,
  // DDR4 bottom (Ch1; U2-U6), reference clock AG5
  input  wire          bot_refclk,
  input  wire          bot_oct_rzqin,
  output wire [0:0]    bot_mem_ck,
  output wire [0:0]    bot_mem_ck_n,
  output wire [16:0]   bot_mem_a,
  output wire [0:0]    bot_mem_act_n,
  output wire [1:0]    bot_mem_ba,
  output wire [0:0]    bot_mem_bg,
  output wire [0:0]    bot_mem_cke,
  output wire [0:0]    bot_mem_cs_n,
  output wire [0:0]    bot_mem_odt,
  output wire [0:0]    bot_mem_reset_n,
  output wire [0:0]    bot_mem_par,
  input  wire [0:0]    bot_mem_alert_n,
  inout  wire [8:0]    bot_mem_dqs,
  inout  wire [8:0]    bot_mem_dqs_n,
  inout  wire [71:0]   bot_mem_dq,
  inout  wire [8:0]    bot_mem_dbi_n
);
  // =========================================================================================
  // power-on pulses (clk_100): IOPLL reset and EMIF global reset may not be tied to constants
  // =========================================================================================
  logic [8:0]  pll_rst_cnt  = 9'd0;
  logic [11:0] emif_rst_cnt = 12'd0;
  always @(posedge clk_100) begin
    if (!pll_rst_cnt[8])   pll_rst_cnt  <= pll_rst_cnt + 9'd1;
    if (!emif_rst_cnt[11]) emif_rst_cnt <= emif_rst_cnt + 12'd1;
  end
  wire  pll_reset  = ~pll_rst_cnt[8];              // 2.56 us
  logic emif_rst_n = 1'b0;                         // released after 20.48 us
  always @(posedge clk_100) emif_rst_n <= emif_rst_cnt[11];

  wire clk_pcie, clk_core, e0_clk, e1_clk;
  wire pcie_app_nreset, pll_locked;
  wire e0_urst_n, e1_urst_n, e0_cal_ok, e0_cal_fail, e1_cal_ok, e1_cal_fail;

  // =========================================================================================
  // PCIe-domain reset (application reset of the hard IP), one copy per receiving unit
  // =========================================================================================
  (* preserve *) logic rst_pcie_ring = 1'b1, rst_pcie_link = 1'b1, rst_pcie_d0 = 1'b1, rst_pcie_d1 = 1'b1;
  always @(posedge clk_pcie) begin
    rst_pcie_ring <= !pcie_app_nreset;
    rst_pcie_link <= !pcie_app_nreset;
    rst_pcie_d0   <= !pcie_app_nreset;
    rst_pcie_d1   <= !pcie_app_nreset;
  end

  // =========================================================================================
  // datapath reset (clk_100): held until the IOPLL is locked, the PCIe application reset is
  // released and both EMIF user resets are released, then 255 cycles; distributed to every
  // datapath clock domain through synchronizers (core, both EMIF user clocks, PCIe side)
  // =========================================================================================
  wire [3:0] dp_in_s;
  tf_cdc_sync #(4) u_sync_dp (.clk(clk_100), .d({pll_locked, pcie_app_nreset, e0_urst_n, e1_urst_n}), .q(dp_in_s));
  logic [7:0] dp_hold = 8'hFF;
  logic       dp_rst_100 = 1'b1;
  always @(posedge clk_100) begin
    if (!emif_rst_n || dp_in_s != 4'b1111) dp_hold <= 8'hFF;
    else if (dp_hold != 8'd0) dp_hold <= dp_hold - 8'd1;
    dp_rst_100 <= !emif_rst_n || (dp_in_s != 4'b1111) || (dp_hold != 8'd0);
  end
  wire dp_rst_core_s, dp_rst_e0_s, dp_rst_e1_s, dp_rst_pcie_s;
  tf_cdc_sync #(1) u_sync_dpc (.clk(clk_core), .d(dp_rst_100), .q(dp_rst_core_s));
  tf_cdc_sync #(1) u_sync_dp0 (.clk(e0_clk),   .d(dp_rst_100), .q(dp_rst_e0_s));
  tf_cdc_sync #(1) u_sync_dp1 (.clk(e1_clk),   .d(dp_rst_100), .q(dp_rst_e1_s));
  tf_cdc_sync #(1) u_sync_dpp (.clk(clk_pcie), .d(dp_rst_100), .q(dp_rst_pcie_s));
  (* preserve *) logic rst_core_a = 1'b1, rst_core_b = 1'b1;
  (* preserve *) logic rst_e0_core = 1'b1, rst_e0_port = 1'b1, rst_e1_core = 1'b1, rst_e1_port = 1'b1;
  (* preserve *) logic rst_dp_pcie_ring = 1'b1, rst_dp_pcie_link = 1'b1, rst_dp_pcie_d0 = 1'b1, rst_dp_pcie_d1 = 1'b1;
  always @(posedge clk_core) begin
    rst_core_a <= dp_rst_core_s;
    rst_core_b <= dp_rst_core_s;
  end
  always @(posedge e0_clk) begin
    rst_e0_core <= dp_rst_e0_s;
    rst_e0_port <= dp_rst_e0_s;
  end
  always @(posedge e1_clk) begin
    rst_e1_core <= dp_rst_e1_s;
    rst_e1_port <= dp_rst_e1_s;
  end
  always @(posedge clk_pcie) begin
    rst_dp_pcie_ring <= dp_rst_pcie_s | !pcie_app_nreset;
    rst_dp_pcie_link <= dp_rst_pcie_s | !pcie_app_nreset;
    rst_dp_pcie_d0   <= dp_rst_pcie_s | !pcie_app_nreset;
    rst_dp_pcie_d1   <= dp_rst_pcie_s | !pcie_app_nreset;
  end

  // =========================================================================================
  // temperature sensor (clk_100, as the Lab 05 / SRU shells). TEMP word: [9:0] code latched
  // after end of conversion, [25:16] raw, [27] eoc, [31:28] conversion count;
  // deg C = code * 693 / 1024 - 265.
  // =========================================================================================
  wire [9:0]  ts_tempout;
  wire        ts_eoc;
  logic [23:0] ts_timer = 24'd0;
  logic        ts_reset = 1'b1;
  (* altera_attribute = "-name SYNCHRONIZER_IDENTIFICATION FORCED" *) logic [2:0] ts_eoc_sync = 3'd0;
  logic [9:0]  ts_raw_m = 10'd0, ts_raw = 10'd0, ts_code = 10'd0;
  logic [3:0]  ts_count = 4'd0;
  logic [7:0]  ts_settle = 8'd0;
  always @(posedge clk_100) begin
    ts_timer    <= ts_timer + 24'd1;
    ts_reset    <= (ts_timer[23:16] == 8'd0);
    ts_eoc_sync <= {ts_eoc_sync[1:0], ts_eoc};
    ts_raw_m    <= ts_tempout;
    ts_raw      <= ts_raw_m;
    if (ts_eoc_sync[2:1] == 2'b01) ts_settle <= 8'd128;
    else if (ts_settle != 8'd0) begin
      ts_settle <= ts_settle - 8'd1;
      if (ts_settle == 8'd1) begin
        ts_code  <= ts_raw;
        ts_count <= ts_count + 4'd1;
      end
    end
  end
  logic [31:0] temp_word_100;
  always @(posedge clk_100) temp_word_100 <= {ts_count, ts_eoc_sync[2], 1'b0, ts_raw, 6'd0, ts_code};
  wire [31:0] temp_word;
  tf_cdc_word #(32) u_cdc_temp (.a_clk(clk_100), .a_rst(!emif_rst_n), .a_data(temp_word_100),
                                .b_clk(clk_pcie), .b_rst(rst_pcie_ring), .b_data(temp_word));

  // DDR calibration status into the PCIe domain {ch1 fail, ch0 fail, ch1 pass, ch0 pass}
  wire [3:0] ddr_cal;
  tf_cdc_sync #(4) u_sync_cal (.clk(clk_pcie), .d({e1_cal_fail, e0_cal_fail, e1_cal_ok, e0_cal_ok}), .q(ddr_cal));

  // =========================================================================================
  // BAR0 register file, ring, executor, DMA engine
  // =========================================================================================
  wire [14:0]  rbr_addr;
  wire         rbr_read, rbr_write, rbr_rvalid;
  wire [31:0]  rbr_wdata, rbr_rdata;

  wire         rd_desc_valid, rd_desc_ready, rd_st_valid;
  wire [159:0] rd_desc_data;
  wire [31:0]  rd_st_data;
  wire         wr_desc_valid, wr_desc_ready, wr_st_valid;
  wire [159:0] wr_desc_data;
  wire [31:0]  wr_st_data;
  wire [63:0]  rdm_address;
  wire         rdm_write, rdm_waitrequest;
  wire [255:0] rdm_writedata;
  wire [31:0]  rdm_byteenable;
  wire [4:0]   rdm_burstcount;
  wire [63:0]  wrm_address;
  wire         wrm_read, wrm_waitrequest, wrm_readdatavalid;
  wire [255:0] wrm_readdata;
  wire [4:0]   wrm_burstcount;
  wire [63:0]  txs_address;
  wire         txs_chipselect, txs_write, txs_read, txs_waitrequest;
  wire [31:0]  txs_writedata;
  wire [3:0]   txs_byteenable;
  wire [4:0]   txs_burstcount;

  wire         ds_valid, ds_ready;
  wire [511:0] ds_desc;
  wire [31:0]  ds_act_beats;
  wire         a_valid, a_ready;
  wire [255:0] a_data;
  wire         o_valid, o_ready, o_last, o_done;
  wire [255:0] o_data;
  wire [3:0]   o_nw;
  wire [63:0]  p_now;

  wire [1:0]   dd_valid, dd_ready, dr_valid, dr_ready;
  wire         dd_write;
  wire [24:0]  dd_addr [2];
  wire [575:0] dd_wdata;
  wire [575:0] dr_data [2];
  wire [31:0]  dd_wr_done [2];
  wire [31:0]  ddr_rd_words [2];
  wire         led_ring_en, led_busy, led_error;

  tf_pcie_poll_ring #(.CORE_CLK_HZ(CORE_CLK_HZ)) u_ring (
    .clk(clk_pcie), .rst(rst_pcie_ring), .dp_rst(rst_dp_pcie_ring),
    .av_address(rbr_addr), .av_read(rbr_read), .av_write(rbr_write), .av_writedata(rbr_wdata),
    .av_readdata(rbr_rdata), .av_readdatavalid(rbr_rvalid),
    .temp_word(temp_word), .ddr_cal(ddr_cal), .now(p_now), .ddr_rd_ch0(ddr_rd_words[0]), .ddr_rd_ch1(ddr_rd_words[1]),
    .ds_valid(ds_valid), .ds_ready(ds_ready), .ds_desc(ds_desc), .ds_act_beats(ds_act_beats),
    .a_valid(a_valid), .a_ready(a_ready), .a_data(a_data),
    .o_valid(o_valid), .o_ready(o_ready), .o_data(o_data), .o_nw(o_nw), .o_last(o_last), .o_done(o_done),
    .dd_valid(dd_valid), .dd_ready(dd_ready), .dd_write(dd_write), .dd_addr(dd_addr), .dd_wdata(dd_wdata),
    .dr_valid(dr_valid), .dr_ready(dr_ready), .dr_data(dr_data), .dd_wr_done(dd_wr_done),
    .rd_desc_valid(rd_desc_valid), .rd_desc_data(rd_desc_data), .rd_desc_ready(rd_desc_ready),
    .rd_st_valid(rd_st_valid), .rd_st_data(rd_st_data),
    .rdm_address(rdm_address), .rdm_write(rdm_write), .rdm_writedata(rdm_writedata),
    .rdm_byteenable(rdm_byteenable), .rdm_burstcount(rdm_burstcount), .rdm_waitrequest(rdm_waitrequest),
    .wr_desc_valid(wr_desc_valid), .wr_desc_data(wr_desc_data), .wr_desc_ready(wr_desc_ready),
    .wr_st_valid(wr_st_valid), .wr_st_data(wr_st_data),
    .wrm_address(wrm_address), .wrm_read(wrm_read), .wrm_burstcount(wrm_burstcount),
    .wrm_waitrequest(wrm_waitrequest), .wrm_readdata(wrm_readdata), .wrm_readdatavalid(wrm_readdatavalid),
    .txs_address(txs_address), .txs_chipselect(txs_chipselect), .txs_write(txs_write),
    .txs_writedata(txs_writedata), .txs_byteenable(txs_byteenable), .txs_burstcount(txs_burstcount),
    .txs_read(txs_read), .txs_waitrequest(txs_waitrequest),
    .led_ring_en(led_ring_en), .led_busy(led_busy), .led_error(led_error)
  );

  // =========================================================================================
  // PCIe <-> core clock link and the matrix core
  // =========================================================================================
  wire          c_desc_valid, c_desc_ready, c_act_valid, c_act_ready;
  wire [511:0]  c_desc;
  wire [255:0]  c_act_data;
  wire          c_out_valid, c_out_ready, c_out_last, c_done, c_busy;
  wire [255:0]  c_out_data;
  wire [3:0]    c_out_nw;
  wire [31:0]   c_done_seq, c_err;
  wire [63:0]   c_cycles, c_counter;
  wire [24:0]   c0_addr, c1_addr;
  wire          c0_read, c0_ready, c0_rvalid, c1_read, c1_ready, c1_rvalid;
  wire [575:0]  c0_rdata, c1_rdata;

  tf_core_link u_link (
    .p_clk(clk_pcie), .p_rst(rst_dp_pcie_link),
    .ds_valid(ds_valid), .ds_ready(ds_ready), .ds_desc(ds_desc), .ds_act_beats(ds_act_beats),
    .a_valid(a_valid), .a_ready(a_ready), .a_data(a_data),
    .o_valid(o_valid), .o_ready(o_ready), .o_data(o_data), .o_nw(o_nw), .o_last(o_last), .o_done(o_done),
    .p_now(p_now),
    .c_clk(clk_core), .c_rst(rst_core_a),
    .desc_valid(c_desc_valid), .desc(c_desc), .desc_ready(c_desc_ready),
    .act_wr_valid(c_act_valid), .act_wr_data(c_act_data), .act_wr_ready(c_act_ready),
    .out_rd_valid(c_out_valid), .out_rd_ready(c_out_ready), .out_rd_data(c_out_data),
    .out_rd_nwords(c_out_nw), .out_rd_last(c_out_last),
    .done(c_done), .done_seq(c_done_seq), .err_flags(c_err), .cycles(c_cycles)
  );

  tf_matrix_core u_core (
    .clk(clk_core), .rst_n(!rst_core_b),
    .desc_valid(c_desc_valid), .desc(c_desc), .desc_ready(c_desc_ready),
    .act_wr_valid(c_act_valid), .act_wr_data(c_act_data), .act_wr_ready(c_act_ready),
    .out_rd_valid(c_out_valid), .out_rd_ready(c_out_ready), .out_rd_data(c_out_data),
    .out_rd_nwords(c_out_nw), .out_rd_last(c_out_last),
    .done(c_done), .done_seq(c_done_seq), .err_flags(c_err), .cycles(c_cycles), .busy(c_busy),
    .cycle_counter(c_counter),
    .ch0_clk(e0_clk), .ch0_rst_n(!rst_e0_core), .ch0_addr(c0_addr), .ch0_read(c0_read), .ch0_ready(c0_ready),
    .ch0_rdata(c0_rdata), .ch0_rvalid(c0_rvalid), .ch0_rd_words(),
    .ch1_clk(e1_clk), .ch1_rst_n(!rst_e1_core), .ch1_addr(c1_addr), .ch1_read(c1_read), .ch1_ready(c1_ready),
    .ch1_rdata(c1_rdata), .ch1_rvalid(c1_rvalid), .ch1_rd_words()
  );

  // =========================================================================================
  // DDR4 channel ports
  // =========================================================================================
  wire         ae_read, ae_write, ae_ready, ae_rvalid, be_read, be_write, be_ready, be_rvalid;
  wire [24:0]  ae_addr, be_addr;
  wire [575:0] ae_wdata, ae_rdata, be_wdata, be_rdata;
  wire [71:0]  ae_be, be_be;
  wire [6:0]   ae_burst, be_burst;

  tf_ddr_port u_ddr0 (
    .e_clk(e0_clk), .e_rst(rst_e0_port),
    .e_read(ae_read), .e_write(ae_write), .e_addr(ae_addr), .e_wdata(ae_wdata), .e_be(ae_be), .e_burst(ae_burst),
    .e_ready(ae_ready), .e_rdata(ae_rdata), .e_rvalid(ae_rvalid),
    .c_addr(c0_addr), .c_read(c0_read), .c_ready(c0_ready), .c_rdata(c0_rdata), .c_rvalid(c0_rvalid),
    .p_clk(clk_pcie), .p_rst(rst_dp_pcie_d0),
    .d_valid(dd_valid[0]), .d_ready(dd_ready[0]), .d_write(dd_write), .d_addr(dd_addr[0]), .d_wdata(dd_wdata),
    .d_r_valid(dr_valid[0]), .d_r_ready(dr_ready[0]), .d_r_data(dr_data[0]),
    .d_wr_done(dd_wr_done[0]), .p_rd_words(ddr_rd_words[0])
  );
  tf_ddr_port u_ddr1 (
    .e_clk(e1_clk), .e_rst(rst_e1_port),
    .e_read(be_read), .e_write(be_write), .e_addr(be_addr), .e_wdata(be_wdata), .e_be(be_be), .e_burst(be_burst),
    .e_ready(be_ready), .e_rdata(be_rdata), .e_rvalid(be_rvalid),
    .c_addr(c1_addr), .c_read(c1_read), .c_ready(c1_ready), .c_rdata(c1_rdata), .c_rvalid(c1_rvalid),
    .p_clk(clk_pcie), .p_rst(rst_dp_pcie_d1),
    .d_valid(dd_valid[1]), .d_ready(dd_ready[1]), .d_write(dd_write), .d_addr(dd_addr[1]), .d_wdata(dd_wdata),
    .d_r_valid(dr_valid[1]), .d_r_ready(dr_ready[1]), .d_r_data(dr_data[1]),
    .d_wr_done(dd_wr_done[1]), .p_rd_words(ddr_rd_words[1])
  );

  // =========================================================================================
  // LEDs (clk_100)
  // =========================================================================================
  wire [8:0] led_s;
  tf_cdc_sync #(9) u_sync_led (.clk(clk_100),
    .d({led_error, led_busy, led_ring_en, pll_locked, pcie_app_nreset, e1_cal_fail, e0_cal_fail, e1_cal_ok, e0_cal_ok}),
    .q(led_s));
  logic [26:0] hb = 27'd0;
  always @(posedge clk_100) hb <= (hb == 27'd99_999_999) ? 27'd0 : hb + 27'd1;
  logic [8:0] led_r = 9'd0;
  always @(posedge clk_100)
    led_r <= {led_s[8:4], hb < 27'd50_000_000, led_s[3] | led_s[2], led_s[1], led_s[0]};
  assign led = led_r;

  // =========================================================================================
  // Platform Designer system (port names follow fpga/shell/make_qsys.tcl exports)
  // =========================================================================================
  tf_shell_sys u_sys (
    .clk_100_clk              (clk_100),
    .reset_reset_n            (1'b1),
    .clk_core_clk             (clk_core),
    .pll_locked_export        (pll_locked),
    .pll_reset_reset          (pll_reset),

    .pcie_refclk_clk          (clk_pcie1),
    .pcie_npor_npor           (1'b1),
    .pcie_npor_pin_perst      (pcie1_perstn),
    .pcie_hip_serial_rx_in0   (pcie1_rx[0]),
    .pcie_hip_serial_rx_in1   (pcie1_rx[1]),
    .pcie_hip_serial_rx_in2   (pcie1_rx[2]),
    .pcie_hip_serial_rx_in3   (pcie1_rx[3]),
    .pcie_hip_serial_rx_in4   (pcie1_rx[4]),
    .pcie_hip_serial_rx_in5   (pcie1_rx[5]),
    .pcie_hip_serial_rx_in6   (pcie1_rx[6]),
    .pcie_hip_serial_rx_in7   (pcie1_rx[7]),
    .pcie_hip_serial_tx_out0  (pcie1_tx[0]),
    .pcie_hip_serial_tx_out1  (pcie1_tx[1]),
    .pcie_hip_serial_tx_out2  (pcie1_tx[2]),
    .pcie_hip_serial_tx_out3  (pcie1_tx[3]),
    .pcie_hip_serial_tx_out4  (pcie1_tx[4]),
    .pcie_hip_serial_tx_out5  (pcie1_tx[5]),
    .pcie_hip_serial_tx_out6  (pcie1_tx[6]),
    .pcie_hip_serial_tx_out7  (pcie1_tx[7]),

    .pcie_coreclk_clk               (clk_pcie),
    .pcie_app_nreset_reset_n        (pcie_app_nreset),

    .pcie_txs_address               (txs_address),
    .pcie_txs_chipselect            (txs_chipselect),
    .pcie_txs_byteenable            (txs_byteenable),
    .pcie_txs_readdata              (),
    .pcie_txs_writedata             (txs_writedata),
    .pcie_txs_read                  (txs_read),
    .pcie_txs_write                 (txs_write),
    .pcie_txs_readdatavalid         (),
    .pcie_txs_waitrequest           (txs_waitrequest),

    .pcie_rd_ast_rx_valid           (rd_desc_valid),
    .pcie_rd_ast_rx_data            (rd_desc_data),
    .pcie_rd_ast_rx_ready           (rd_desc_ready),
    .pcie_rd_ast_tx_valid           (rd_st_valid),
    .pcie_rd_ast_tx_data            (rd_st_data),
    .pcie_wr_ast_rx_valid           (wr_desc_valid),
    .pcie_wr_ast_rx_data            (wr_desc_data),
    .pcie_wr_ast_rx_ready           (wr_desc_ready),
    .pcie_wr_ast_tx_valid           (wr_st_valid),
    .pcie_wr_ast_tx_data            (wr_st_data),

    .pcie_dma_rd_master_address       (rdm_address),
    .pcie_dma_rd_master_write         (rdm_write),
    .pcie_dma_rd_master_writedata     (rdm_writedata),
    .pcie_dma_rd_master_waitrequest   (rdm_waitrequest),
    .pcie_dma_rd_master_burstcount    (rdm_burstcount),
    .pcie_dma_rd_master_byteenable    (rdm_byteenable),
    .pcie_dma_wr_master_address       (wrm_address),
    .pcie_dma_wr_master_read          (wrm_read),
    .pcie_dma_wr_master_readdata      (wrm_readdata),
    .pcie_dma_wr_master_waitrequest   (wrm_waitrequest),
    .pcie_dma_wr_master_burstcount    (wrm_burstcount),
    .pcie_dma_wr_master_readdatavalid (wrm_readdatavalid),

    .temp_corectl_corectl        (1'b1),
    .temp_reset_reset            (ts_reset),
    .temp_tempout_tempout        (ts_tempout),
    .temp_eoc_eoc                (ts_eoc),

    .regs_br_m0_waitrequest      (1'b0),
    .regs_br_m0_readdata         (rbr_rdata),
    .regs_br_m0_readdatavalid    (rbr_rvalid),
    .regs_br_m0_burstcount       (),
    .regs_br_m0_writedata        (rbr_wdata),
    .regs_br_m0_address          (rbr_addr),
    .regs_br_m0_write            (rbr_write),
    .regs_br_m0_read             (rbr_read),
    .regs_br_m0_byteenable       (),
    .regs_br_m0_debugaccess      (),

    // EMIF top (Ch0)
    .emif_top_global_reset_reset_sink_reset_n       (emif_rst_n),
    .emif_top_pll_ref_clk_clock_sink_clk            (top_refclk),
    .emif_top_oct_conduit_end_oct_rzqin             (top_oct_rzqin),
    .emif_top_mem_conduit_end_mem_ck                (top_mem_ck),
    .emif_top_mem_conduit_end_mem_ck_n              (top_mem_ck_n),
    .emif_top_mem_conduit_end_mem_a                 (top_mem_a),
    .emif_top_mem_conduit_end_mem_act_n             (top_mem_act_n),
    .emif_top_mem_conduit_end_mem_ba                (top_mem_ba),
    .emif_top_mem_conduit_end_mem_bg                (top_mem_bg),
    .emif_top_mem_conduit_end_mem_cke               (top_mem_cke),
    .emif_top_mem_conduit_end_mem_cs_n              (top_mem_cs_n),
    .emif_top_mem_conduit_end_mem_odt               (top_mem_odt),
    .emif_top_mem_conduit_end_mem_reset_n           (top_mem_reset_n),
    .emif_top_mem_conduit_end_mem_par               (top_mem_par),
    .emif_top_mem_conduit_end_mem_alert_n           (top_mem_alert_n),
    .emif_top_mem_conduit_end_mem_dqs               (top_mem_dqs),
    .emif_top_mem_conduit_end_mem_dqs_n             (top_mem_dqs_n),
    .emif_top_mem_conduit_end_mem_dq                (top_mem_dq),
    .emif_top_mem_conduit_end_mem_dbi_n             (top_mem_dbi_n),
    .emif_top_status_conduit_end_local_cal_success  (e0_cal_ok),
    .emif_top_status_conduit_end_local_cal_fail     (e0_cal_fail),
    .emif_top_emif_usr_reset_reset_source_reset_n   (e0_urst_n),
    .emif_top_emif_usr_clk_clock_source_clk         (e0_clk),
    .emif_top_ctrl_amm_avalon_slave_0_waitrequest_n (ae_ready),
    .emif_top_ctrl_amm_avalon_slave_0_read          (ae_read),
    .emif_top_ctrl_amm_avalon_slave_0_write         (ae_write),
    .emif_top_ctrl_amm_avalon_slave_0_address       (ae_addr),
    .emif_top_ctrl_amm_avalon_slave_0_readdata      (ae_rdata),
    .emif_top_ctrl_amm_avalon_slave_0_writedata     (ae_wdata),
    .emif_top_ctrl_amm_avalon_slave_0_burstcount    (ae_burst),
    .emif_top_ctrl_amm_avalon_slave_0_byteenable    (ae_be),
    .emif_top_ctrl_amm_avalon_slave_0_readdatavalid (ae_rvalid),

    // EMIF bottom (Ch1)
    .emif_bot_global_reset_reset_sink_reset_n       (emif_rst_n),
    .emif_bot_pll_ref_clk_clock_sink_clk            (bot_refclk),
    .emif_bot_oct_conduit_end_oct_rzqin             (bot_oct_rzqin),
    .emif_bot_mem_conduit_end_mem_ck                (bot_mem_ck),
    .emif_bot_mem_conduit_end_mem_ck_n              (bot_mem_ck_n),
    .emif_bot_mem_conduit_end_mem_a                 (bot_mem_a),
    .emif_bot_mem_conduit_end_mem_act_n             (bot_mem_act_n),
    .emif_bot_mem_conduit_end_mem_ba                (bot_mem_ba),
    .emif_bot_mem_conduit_end_mem_bg                (bot_mem_bg),
    .emif_bot_mem_conduit_end_mem_cke               (bot_mem_cke),
    .emif_bot_mem_conduit_end_mem_cs_n              (bot_mem_cs_n),
    .emif_bot_mem_conduit_end_mem_odt               (bot_mem_odt),
    .emif_bot_mem_conduit_end_mem_reset_n           (bot_mem_reset_n),
    .emif_bot_mem_conduit_end_mem_par               (bot_mem_par),
    .emif_bot_mem_conduit_end_mem_alert_n           (bot_mem_alert_n),
    .emif_bot_mem_conduit_end_mem_dqs               (bot_mem_dqs),
    .emif_bot_mem_conduit_end_mem_dqs_n             (bot_mem_dqs_n),
    .emif_bot_mem_conduit_end_mem_dq                (bot_mem_dq),
    .emif_bot_mem_conduit_end_mem_dbi_n             (bot_mem_dbi_n),
    .emif_bot_status_conduit_end_local_cal_success  (e1_cal_ok),
    .emif_bot_status_conduit_end_local_cal_fail     (e1_cal_fail),
    .emif_bot_emif_usr_reset_reset_source_reset_n   (e1_urst_n),
    .emif_bot_emif_usr_clk_clock_source_clk         (e1_clk),
    .emif_bot_ctrl_amm_avalon_slave_0_waitrequest_n (be_ready),
    .emif_bot_ctrl_amm_avalon_slave_0_read          (be_read),
    .emif_bot_ctrl_amm_avalon_slave_0_write         (be_write),
    .emif_bot_ctrl_amm_avalon_slave_0_address       (be_addr),
    .emif_bot_ctrl_amm_avalon_slave_0_readdata      (be_rdata),
    .emif_bot_ctrl_amm_avalon_slave_0_writedata     (be_wdata),
    .emif_bot_ctrl_amm_avalon_slave_0_burstcount    (be_burst),
    .emif_bot_ctrl_amm_avalon_slave_0_byteenable    (be_be),
    .emif_bot_ctrl_amm_avalon_slave_0_readdatavalid (be_rvalid)
  );
endmodule

`default_nettype wire
