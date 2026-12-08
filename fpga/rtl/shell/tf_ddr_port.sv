// TritFabric WP-2.2b - one DDR4 channel port (EMIF user clock, 266.667 MHz): Lab 05 boundary
// register stage + ownership mux between the matrix-core streamer and the shell DMA.
//
//   core streamer (EMIF clock, Avalon-MM burst-1 read master: c_read / c_addr held until
//   c_ready; read data never back-pressured, the streamer reserves its ring space)
//   DMA  (PCIe core clock): command async FIFO {write, addr, wdata} -> here; read data back
//   through a return async FIFO. DMA reads are only taken when the return FIFO has room for
//   every DMA read not yet returned (registered credit, one spare entry for its staleness).
//
//   Command path (MS-FPGA1768-Hardware-Lab projects/05_ddr4/ddr_port.sv, verified on this card):
//   registered ready (count_n <= 1) -> capture register -> 4-entry FIFO (registers) -> output
//   register that drives the EMIF Avalon port directly (the hard I/O tile wants a register next
//   to the I/O column). burstcount 1 (one 576-bit word = one BL8 burst), byte enables all ones.
//
//   Ownership: one source at a time (the shell executes descriptors serially, so the core and
//   the DMA are never active together). The owner changes only after the port has been quiet
//   for 4 cycles (nothing captured / queued / issued / returning, no read outstanding) while the
//   current owner presents nothing and the other one presents a command; read data is routed by
//   the owner, so no per-read tag is needed.
//   WP-2.2b timing: local reset copies; register slices (tf_rslice) between the PCIe-side
//   executor and the command / return async FIFOs.
//   d_wr_done counts DMA writes accepted by the EMIF (Gray counter into the PCIe domain): the
//   shell completes an OP_DMA_H2D_DDR only when every write is accepted, so a following GEMM on
//   the same channel (same in-order command path) reads the new data.

`default_nettype none

module tf_ddr_port #(
  parameter int CMD_DEPTH = 16,
  parameter int RET_DEPTH = 32
) (
  // ---- EMIF user clock domain ----
  input  wire logic          e_clk,
  input  wire logic          e_rst,
  output logic               e_read,
  output logic               e_write,
  output logic [24:0]        e_addr,
  output logic [575:0]       e_wdata,
  output logic [71:0]        e_be,
  output logic [6:0]         e_burst,
  input  wire logic          e_ready,          // = waitrequest_n
  input  wire logic [575:0]  e_rdata,
  input  wire logic          e_rvalid,
  // core streamer
  input  wire logic [24:0]   c_addr,
  input  wire logic          c_read,
  output logic               c_ready,
  output logic [575:0]       c_rdata,
  output logic               c_rvalid,
  // ---- PCIe core clock domain (shell DMA) ----
  input  wire logic          p_clk,
  input  wire logic          p_rst,
  input  wire logic          d_valid,
  output logic               d_ready,
  input  wire logic          d_write,
  input  wire logic [24:0]   d_addr,
  input  wire logic [575:0]  d_wdata,
  output logic               d_r_valid,
  input  wire logic          d_r_ready,
  output logic [575:0]       d_r_data,
  output logic [31:0]        d_wr_done,        // DMA writes accepted by the EMIF (PCIe domain)
  output logic [31:0]        p_rd_words        // all read words returned (PCIe domain snapshot)
);
  localparam int CW  = 1 + 25 + 576;           // {write, addr, wdata}
  localparam int RCW = $clog2(RET_DEPTH + 1);

  // local reset copies (WP-2.2b timing: the shell-wide reset nets reach this port from far away)
  logic e_rst_q, p_rst_q;
  always_ff @(posedge e_clk) e_rst_q <= e_rst;
  always_ff @(posedge p_clk) p_rst_q <= p_rst;

  // ---------------------------------------------------------------------------------------
  // DMA command / return async FIFOs (MLAB); register slices on the PCIe side (the executor
  // sits next to the PCIe hard IP, this port next to its EMIF: WP-2.2b timing)
  // ---------------------------------------------------------------------------------------
  logic          cs_v, cs_r;
  logic [CW-1:0] cs_d;
  tf_rslice #(.W(CW)) u_cs (
    .clk(p_clk), .rst(p_rst_q), .s_valid(d_valid), .s_ready(d_ready), .s_data({d_write, d_addr, d_wdata}),
    .m_valid(cs_v), .m_ready(cs_r), .m_data(cs_d)
  );
  logic          dc_v, dc_take;
  logic [CW-1:0] dc_d;
  tf_afifo #(.W(CW), .DEPTH(CMD_DEPTH)) u_cmd (
    .w_clk(p_clk), .w_rst(p_rst_q), .w_valid(cs_v), .w_ready(cs_r), .w_data(cs_d),
    .w_level(), .r_clk(e_clk), .r_rst(e_rst_q), .r_valid(dc_v), .r_ready(dc_take), .r_data(dc_d)
  );
  logic           ret_wv;
  // never merged with c_rdata (same source register rd1): the return FIFO and the core streamer
  // sit in different places (WP-2.2b timing)
  (* dont_merge *) logic [575:0]   ret_wd;
  logic [RCW-1:0] ret_lvl;
  logic           rt_v, rt_r;
  logic [575:0]   rt_d;
  tf_afifo #(.W(576), .DEPTH(RET_DEPTH)) u_ret (
    .w_clk(e_clk), .w_rst(e_rst_q), .w_valid(ret_wv), .w_ready(), .w_data(ret_wd), .w_level(ret_lvl),
    .r_clk(p_clk), .r_rst(p_rst_q), .r_valid(rt_v), .r_ready(rt_r), .r_data(rt_d)
  );
  tf_rslice #(.W(576)) u_rs (
    .clk(p_clk), .rst(p_rst_q), .s_valid(rt_v), .s_ready(rt_r), .s_data(rt_d),
    .m_valid(d_r_valid), .m_ready(d_r_ready), .m_data(d_r_data)
  );

  // ---------------------------------------------------------------------------------------
  // command path
  // ---------------------------------------------------------------------------------------
  logic          own_dma;                      // 0 = core streamer, 1 = DMA
  logic          rdy_r;                        // registered "may capture" (Lab 05 p_ready rule)
  logic          rd_credit;                    // registered: a DMA read may be captured
  logic          in_v;
  logic [CW-1:0] in_cmd;
  (* ramstyle = "logic" *) logic [CW-1:0] fifo [4];
  logic [1:0]    wp, rp;
  logic [2:0]    count;
  logic          o_valid;
  logic [CW-1:0] o_cmd;

  wire           dc_is_wr  = dc_d[CW-1];
  assign c_ready  = rdy_r && !own_dma;
  assign dc_take  = rdy_r && own_dma && dc_v && (dc_is_wr || rd_credit);
  wire           c_cap     = c_ready && c_read;
  wire           cap       = c_cap || dc_take;
  wire [CW-1:0]  cap_cmd   = own_dma ? dc_d : {1'b0, c_addr, 576'd0};

  wire           head_v  = (count != 3'd0);
  wire           o_take  = o_valid && e_ready;
  wire           pop     = head_v && (!o_valid || o_take);
  wire           in_push = in_v && (count != 3'd4);
  wire [2:0]     count_n = count + {2'd0, in_push} - {2'd0, pop};

  assign e_read  = o_valid && !o_cmd[CW-1];
  assign e_write = o_valid &&  o_cmd[CW-1];
  assign e_addr  = o_cmd[CW-2 -: 25];
  assign e_wdata = o_cmd[575:0];
  assign e_be    = {72{1'b1}};
  assign e_burst = 7'd1;

  // read / write accounting
  logic          rd_iss_r, wr_iss_r, dma_rd_cap_r;
  logic [7:0]    rd_out;                       // reads issued to the EMIF, data not yet delivered
  logic [RCW:0]  dma_rd_pend;                  // DMA reads captured, not yet in the return FIFO
  logic          rv1;
  logic [575:0]  rd1;
  logic          ret_r, dma_ret_r;
  logic [2:0]    quiet;
  wire           busy_now = in_v || (count != 3'd0) || o_valid || rd_iss_r || rv1 || ret_r || (rd_out != 8'd0);

  always_ff @(posedge e_clk) begin
    // capture -> FIFO -> output register
    if (cap) begin
      in_cmd <= cap_cmd;
      in_v   <= 1'b1;
    end else if (in_push) begin
      in_v   <= 1'b0;
    end
    if (in_push) begin
      fifo[wp] <= in_cmd;
      wp       <= wp + 2'd1;
    end
    if (pop) begin
      rp      <= rp + 2'd1;
      o_cmd   <= fifo[rp];
      o_valid <= 1'b1;
    end else if (o_take) begin
      o_valid <= 1'b0;
    end
    count <= count_n;
    // registered ready: at most two more captures can follow a ready computed with count_n <= 1
    rdy_r <= (count_n <= 3'd1);

    // accounting (increments registered first, Lab 05 timing lesson)
    rd_iss_r     <= e_read && e_ready;
    wr_iss_r     <= e_write && e_ready && own_dma;
    dma_rd_cap_r <= dc_take && !dc_is_wr;
    ret_r        <= rv1;
    dma_ret_r    <= rv1 && own_dma;
    rd_out       <= rd_out + (rd_iss_r ? 8'd1 : 8'd0) - (ret_r ? 8'd1 : 8'd0);
    dma_rd_pend  <= dma_rd_pend + (dma_rd_cap_r ? 1'b1 : 1'b0) - (dma_ret_r ? 1'b1 : 1'b0);
    // credit: every DMA read not yet returned has a return-FIFO slot (+2 spare for staleness)
    rd_credit    <= ((RCW+1)'(dma_rd_pend) + (RCW+1)'(ret_lvl) + (RCW+1)'(3)) <= (RCW+1)'(RET_DEPTH);

    // read data: one register stage, then routed by the owner. rv1 / rd1 are plain copies of the
    // EMIF outputs (the fitter places them next to the I/O tile as periphery-core transfer
    // registers); readdatavalid is 0 while the EMIF is in reset, so rv1 needs no reset.
    rv1 <= e_rvalid;
    rd1 <= e_rdata;
    c_rvalid <= rv1 && !own_dma;
    c_rdata  <= rd1;
    ret_wv   <= rv1 && own_dma;
    ret_wd   <= rd1;

    // ownership
    if (busy_now) quiet <= 3'd0;
    else if (quiet != 3'd4) quiet <= quiet + 3'd1;
    if (quiet == 3'd4 && !busy_now) begin
      if (!own_dma && !c_read && dc_v) begin
        own_dma <= 1'b1;
        quiet   <= 3'd0;
      end else if (own_dma && !dc_v && c_read) begin
        own_dma <= 1'b0;
        quiet   <= 3'd0;
      end
    end

    if (e_rst_q) begin
      in_v        <= 1'b0;
      wp          <= 2'd0;
      rp          <= 2'd0;
      count       <= 3'd0;
      o_valid     <= 1'b0;
      rdy_r       <= 1'b0;
      rd_iss_r    <= 1'b0;
      wr_iss_r    <= 1'b0;
      dma_rd_cap_r <= 1'b0;
      ret_r       <= 1'b0;
      dma_ret_r   <= 1'b0;
      rd_out      <= 8'd0;
      dma_rd_pend <= '0;
      rd_credit   <= 1'b0;
      c_rvalid    <= 1'b0;
      ret_wv      <= 1'b0;
      quiet       <= 3'd0;
      own_dma     <= 1'b0;
    end
  end

  // ---------------------------------------------------------------------------------------
  // counters into the PCIe domain
  // ---------------------------------------------------------------------------------------
  tf_cdc_count #(32) u_wrc (
    .a_clk(e_clk), .a_rst(e_rst_q), .a_inc(wr_iss_r), .a_count(),
    .b_clk(p_clk), .b_rst(p_rst_q), .b_count(d_wr_done)
  );
  logic [31:0] rd_words;
  always_ff @(posedge e_clk) begin
    if (ret_r) rd_words <= rd_words + 32'd1;
    if (e_rst_q) rd_words <= 32'd0;
  end
  tf_cdc_word #(32) u_rdw (
    .a_clk(e_clk), .a_rst(e_rst_q), .a_data(rd_words), .b_clk(p_clk), .b_rst(p_rst_q), .b_data(p_rd_words)
  );

`ifndef SYNTHESIS
  always_ff @(posedge e_clk) if (!e_rst_q) begin
    if (cap && in_v && !in_push) $error("%m: capture register overflow");
    if (in_push && count == 3'd4) $error("%m: command FIFO overflow");
    if (rv1 && own_dma && !u_ret.w_ready) $error("%m: DMA return FIFO overflow");
    if (e_rvalid && rd_out == 8'd0 && !rd_iss_r) $error("%m: unexpected read data");
  end
`endif
endmodule

`default_nettype wire
