// TritFabric WP-2.2b - external descriptor controller for the Arria 10 PCIe Gen3 x8 Avalon-MM
// DMA hard IP (internal_controller_hwtcl = 0), PCIe core clock domain (constrained 256 MHz).
//
// Hard-IP facts (Quartus 25.1 data mover RTL altpcieav_dma_rd.sv / altpcieav_dma_wr_*_2.sv, as
// used by MS-FPGA1768-Hardware-Lab projects/07_dma, verified on this board at 7.1 GB/s / dir):
//   descriptor (rd_ast_rx / wr_ast_rx, 160 b): [63:0] source, [127:64] destination,
//     [145:128] length in dwords, [153:146] ID, [159:154] 0. readyLatency 3: a descriptor is
//     issued only if ready was high 3 cycles earlier and nothing was issued in the 3 cycles
//     before (at most one descriptor inside the ready-latency window), exactly as Lab 07.
//   status (rd_ast_tx / wr_ast_tx, 32 b, no ready): [7:0] ID, [8] done (read: 0 = flushed).
//     Read status follows the descriptor's last Avalon write; write status follows its last TLP.
//   dma_rd_master writes host data into the FPGA (bursts 1..16, possibly out of address order);
//   dma_wr_master reads FPGA data (pipelined, burst 1..16). An unaligned write-DMA source gets a
//   1-beat head read and a 1-beat tail read (altpcieav_dma_wr_readmem_2 SEND_HEAD / SEND_TAIL).
//
// H2D server: a request {host addr (32-byte aligned, bit 63 = host window), beats} is cut into
//   hard-IP read descriptors of <= 4 KiB that never cross a 4 KiB host page (so never a 4 MiB
//   window chunk) nor the end of the 64 KiB landing ring. Beats land at their Avalon address
//   (any order); a descriptor's beats become visible to the in-order consumer once its status
//   (matched by ID, any order) is back. Output: one 256-bit beat / cycle, `last` per request,
//   `err` = the beat came from a descriptor whose status reported done = 0.
// D2H server: a request {host addr (dword aligned), dwords per row, row stride, rows} consumes a
//   stream of 1..8-dword beats (a beat never straddles a row; `last` ends the request) and packs
//   it into the 64 KiB staging RAM at the destination's own 4 KiB phase (staging byte S == host
//   byte D mod 4096), so every hard-IP write descriptor (one per row x host page segment) has
//   src == dst mod 32: the mover never realigns, and heads / tails use its native byte enables.
// TXS: completion records / head write-back as single-dword posted writes (Lab 07 dma_txs_writer
//   discipline), dwords 1..n-1 first and dword 0 (seq_id) last.

`default_nettype none

// Simple dual-port RAM (M20K) with LAT cycles of read latency: registered address, registered
// output, and for LAT = 3 one more register (the 64 KiB rings span many M20K columns; WP-2.2b).
module tf_ram_2c #(
  parameter int W   = 256,
  parameter int AW  = 11,
  parameter int LAT = 2
) (
  input  wire logic          clk,
  input  wire logic          we,
  input  wire logic [AW-1:0] waddr,
  input  wire logic [W-1:0]  wdata,
  input  wire logic [AW-1:0] raddr,
  output logic      [W-1:0]  rdata
);
  (* ramstyle = "M20K, no_rw_check" *) logic [W-1:0] mem [2**AW];
  logic [W-1:0] q1, q2;
  always_ff @(posedge clk) begin
    if (we) mem[waddr] <= wdata;
    q1 <= mem[raddr];
    q2 <= q1;
  end
  if (LAT == 3) begin : g_l3
    always_ff @(posedge clk) rdata <= q2;
  end else begin : g_l2
    assign rdata = q2;
  end
endmodule

// 64-entry x 64-bit host chunk table copy with a 1-cycle registered read.
module tf_chunk_tbl (
  input  wire logic        clk,
  input  wire logic        we,
  input  wire logic [5:0]  widx,
  input  wire logic [63:0] wdata,
  input  wire logic [5:0]  ridx,
  output logic      [63:0] rdata
);
  (* ramstyle = "MLAB, no_rw_check" *) logic [63:0] mem [64];
  always_ff @(posedge clk) begin
    if (we) mem[widx] <= wdata;
    rdata <= mem[ridx];
  end
endmodule

module tf_pcie_dma_engine #(
  parameter int H2D_AW   = 11,   // landing ring: 2^11 beats = 64 KiB
  parameter int D2H_AW   = 11,   // staging RAM:  2^11 beats = 64 KiB
  parameter int MAX_INFL = 32    // hard-IP descriptors in flight (+ landed, unconsumed) per direction
) (
  input  wire logic          clk,
  input  wire logic          rst,
  // ---- chunk table (BAR0) ----
  input  wire logic          tbl_we,
  input  wire logic [5:0]    tbl_idx,
  input  wire logic [63:0]   tbl_data,
  // ---- H2D ----
  input  wire logic          h2d_req_valid,
  output logic               h2d_req_ready,
  input  wire logic [63:0]   h2d_req_addr,
  input  wire logic [31:0]   h2d_req_beats,
  output logic               h2d_out_valid,
  input  wire logic          h2d_out_ready,
  output logic [255:0]       h2d_out_data,
  output logic               h2d_out_last,
  output logic               h2d_out_err,
  output logic               h2d_idle,
  // ---- D2H ----
  input  wire logic          d2h_req_valid,
  output logic               d2h_req_ready,
  input  wire logic [63:0]   d2h_req_addr,
  input  wire logic [31:0]   d2h_req_row_dw,
  input  wire logic [31:0]   d2h_req_stride,
  input  wire logic [15:0]   d2h_req_rows,
  input  wire logic          d2h_in_valid,
  output logic               d2h_in_ready,
  input  wire logic [255:0]  d2h_in_data,
  input  wire logic [3:0]    d2h_in_nw,
  input  wire logic          d2h_in_last,
  output logic               d2h_idle,
  // ---- TXS record writer ----
  input  wire logic          rec_valid,
  output logic               rec_ready,
  input  wire logic [63:0]   rec_addr,
  input  wire logic [2:0]    rec_ndw,
  input  wire logic [127:0]  rec_data,
  output logic               txs_idle,
  // ---- perf ----
  output logic [31:0]        st_h2d_desc,
  output logic [31:0]        st_d2h_desc,
  // ---- hard IP: read DMA (host -> FPGA) ----
  output logic               rd_desc_valid,
  output logic [159:0]       rd_desc_data,
  input  wire logic          rd_desc_ready,
  input  wire logic          rd_st_valid,
  input  wire logic [31:0]   rd_st_data,
  input  wire logic [63:0]   rdm_address,
  input  wire logic          rdm_write,
  input  wire logic [255:0]  rdm_writedata,
  input  wire logic [31:0]   rdm_byteenable,
  input  wire logic [4:0]    rdm_burstcount,
  output logic               rdm_waitrequest,
  // ---- hard IP: write DMA (FPGA -> host) ----
  output logic               wr_desc_valid,
  output logic [159:0]       wr_desc_data,
  input  wire logic          wr_desc_ready,
  input  wire logic          wr_st_valid,
  input  wire logic [31:0]   wr_st_data,
  input  wire logic [63:0]   wrm_address,
  input  wire logic          wrm_read,
  input  wire logic [4:0]    wrm_burstcount,
  output logic               wrm_waitrequest,
  output logic [255:0]       wrm_readdata,
  output logic               wrm_readdatavalid,
  // ---- hard IP: TX slave ----
  output logic [63:0]        txs_address,
  output logic               txs_chipselect,
  output logic               txs_write,
  output logic [31:0]        txs_writedata,
  output logic [3:0]         txs_byteenable,
  output logic [4:0]         txs_burstcount,
  output logic               txs_read,
  input  wire logic          txs_waitrequest
);
  localparam int HB  = 2 ** H2D_AW;          // landing ring beats
  localparam int DB  = 2 ** D2H_AW;          // staging beats
  localparam int IW  = 6;                    // descriptor ID bits (IDs 0..63, <= 32 live)
  localparam int RCW = $clog2(MAX_INFL + 1);

  // ===========================================================================================
  // chunk table copies (H2D issue, D2H issue, TXS)
  // ===========================================================================================
  logic [5:0]  ht_idx, dt_idx, tt_idx;
  logic [63:0] ht_q, dt_q, tt_q;
  tf_chunk_tbl u_tbl_h (.clk(clk), .we(tbl_we), .widx(tbl_idx), .wdata(tbl_data), .ridx(ht_idx), .rdata(ht_q));
  tf_chunk_tbl u_tbl_d (.clk(clk), .we(tbl_we), .widx(tbl_idx), .wdata(tbl_data), .ridx(dt_idx), .rdata(dt_q));
  tf_chunk_tbl u_tbl_t (.clk(clk), .we(tbl_we), .widx(tbl_idx), .wdata(tbl_data), .ridx(tt_idx), .rdata(tt_q));

  // ===========================================================================================
  // H2D: request queue, descriptor issue, landing ring, status tracking, in-order consumer
  // ===========================================================================================
  logic [95:0] hq_dout;
  logic        hq_empty, hq_full, hq_pop;
  tf_sfifo #(.W(96), .D(4)) u_hq (
    .clk(clk), .rst(rst), .push(h2d_req_valid && !hq_full), .din({h2d_req_beats, h2d_req_addr}),
    .pop(hq_pop), .dout(hq_dout), .empty(hq_empty), .full(hq_full), .count()
  );
  assign h2d_req_ready = !hq_full;

  // consumer request lengths (pushed when the issue side takes a request)
  logic [31:0] hc_dout;
  logic        hc_empty, hc_full, hc_pop;

  typedef enum logic [2:0] {HI_IDLE, HI_LOOK, HI_LOOKW, HI_PREP, HI_PREP2, HI_ISSUE} hi_e;
  hi_e         hi_st;
  logic [63:0] hi_addr;        // host (window) address of the next beat
  logic [31:0] hi_left;        // beats left in the current request
  logic [H2D_AW:0] h_swp;      // landing-ring allocation pointer (beats, wraps at 2*HB)
  logic [H2D_AW:0] h_srp;      // consumer pointer
  logic [7:0]  hi_n;           // beats in the descriptor being prepared (1..128)
  logic [63:0] hi_bus;
  logic [IW:0] h_issued;       // descriptors issued (mod 2^(IW+1))
  logic [IW:0] h_retired;      // descriptors fully consumed
  logic [2:0]  h_rq;           // desc_ready history
  logic [1:0]  h_cool;
  logic        h_space_ok, h_rec_ok;
  logic [H2D_AW:0] h_end [MAX_INFL];   // landing end pointer per live descriptor slot
  logic [(1<<IW)-1:0] h_done, h_errb;

  // registered hard-IP status
  logic        h_stv;
  logic [31:0] h_std;
  always_ff @(posedge clk) begin
    h_stv <= rd_st_valid && !rst;
    h_std <= rd_st_data;
  end

  wire [8:0]  hi_page_left = 9'd128 - {2'b00, hi_addr[11:5]};
  wire [H2D_AW:0] hi_ring_left = (H2D_AW+1)'(HB) - {1'b0, h_swp[H2D_AW-1:0]};
  logic [31:0] hi_n_c;
  always_comb begin
    hi_n_c = hi_left;
    if (hi_n_c > 32'(hi_page_left)) hi_n_c = 32'(hi_page_left);
    if (hi_n_c > 32'(hi_ring_left)) hi_n_c = 32'(hi_ring_left);
  end
  wire h_can_issue = h_rq[2] && (h_cool == 2'd0) && h_space_ok && h_rec_ok;

  always_comb begin
    rd_desc_valid = (hi_st == HI_ISSUE) && h_can_issue;
    hq_pop = (hi_st == HI_IDLE) && !hq_empty && !hc_full;
  end
  assign ht_idx = hi_addr[27:22];

  tf_sfifo #(.W(32), .D(8)) u_hc (
    .clk(clk), .rst(rst), .push(hq_pop), .din(hq_dout[95:64]), .pop(hc_pop), .dout(hc_dout),
    .empty(hc_empty), .full(hc_full), .count()
  );

  always_ff @(posedge clk) begin
    h_rq <= {h_rq[1:0], rd_desc_ready};
    if (h_cool != 2'd0) h_cool <= h_cool - 2'd1;
    // conservative space / record checks (pointers only move in the safe direction meanwhile)
    h_space_ok <= ((H2D_AW+1)'(h_swp - h_srp) + (H2D_AW+1)'(hi_n)) <= (H2D_AW+1)'(HB);
    h_rec_ok   <= (IW+1)'(h_issued - h_retired) < (IW+1)'(MAX_INFL);
    case (hi_st)
      HI_IDLE: if (hq_pop) begin
        hi_addr <= hq_dout[63:0];
        hi_left <= hq_dout[95:64];
        hi_st   <= (hq_dout[95:64] == 32'd0) ? HI_IDLE : HI_LOOK;
      end
      HI_LOOK:  hi_st <= HI_LOOKW;                      // table index = hi_addr[27:22]
      HI_LOOKW: hi_st <= HI_PREP;                       // ht_q valid
      HI_PREP: begin
        hi_n   <= 8'(hi_n_c);
        hi_bus <= hi_addr[63] ? (ht_q + {42'd0, hi_addr[21:0]}) : hi_addr;
        hi_st  <= HI_PREP2;
      end
      HI_PREP2: begin
        rd_desc_data <= {6'd0, 1'b0, 1'b0, h_issued[IW-1:0], 18'({hi_n, 3'b000}),
                         {48'd0, 16'({h_swp[H2D_AW-1:0], 5'd0})}, hi_bus};
        hi_st <= HI_ISSUE;
      end
      HI_ISSUE: if (h_can_issue) begin
        h_cool   <= 2'd3;
        h_issued <= h_issued + 1'b1;
        h_end[h_issued[$clog2(MAX_INFL)-1:0]] <= h_swp + (H2D_AW+1)'(hi_n);
        h_swp    <= h_swp + (H2D_AW+1)'(hi_n);
        hi_addr  <= hi_addr + {53'd0, hi_n, 5'd0};
        hi_left  <= hi_left - 32'(hi_n);
        hi_st    <= (hi_left == 32'(hi_n)) ? HI_IDLE : HI_LOOK;
      end
      default: hi_st <= HI_IDLE;
    endcase
    if (rst) begin
      hi_st      <= HI_IDLE;
      h_rq       <= 3'd0;
      h_cool     <= 2'd0;
      h_issued   <= '0;
      h_swp      <= '0;
      h_space_ok <= 1'b0;
      h_rec_ok   <= 1'b0;
    end
  end

  // landing writes: dma_rd_master beats (never back-pressured)
  logic        lw_v;
  logic [H2D_AW-1:0] lw_a;
  logic [255:0] lw_d;
  logic [4:0]  rb_rem;
  logic [63:0] rb_nxt;
  assign rdm_waitrequest = 1'b0;
  always_ff @(posedge clk) begin
    lw_v <= 1'b0;
    if (rdm_write) begin
      lw_v <= 1'b1;
      lw_d <= rdm_writedata;
      if (rb_rem == 5'd0) begin
        lw_a   <= rdm_address[H2D_AW+4:5];
        rb_nxt <= rdm_address + 64'd32;
        rb_rem <= rdm_burstcount - 5'd1;
      end else begin
        lw_a   <= rb_nxt[H2D_AW+4:5];
        rb_nxt <= rb_nxt + 64'd32;
        rb_rem <= rb_rem - 5'd1;
      end
    end
    if (rst) begin
      lw_v   <= 1'b0;
      rb_rem <= 5'd0;
    end
  end
  logic [H2D_AW-1:0] lr_a;
  logic [255:0]      lr_q;
  tf_ram_2c #(.W(256), .AW(H2D_AW), .LAT(3)) u_land (.clk(clk), .we(lw_v), .waddr(lw_a), .wdata(lw_d), .raddr(lr_a), .rdata(lr_q));

  // status -> done / err bitmaps (by ID); the consumer retires descriptors in issue order
  wire [IW-1:0] h_head_id = h_retired[IW-1:0];
  logic         h_head_done, h_head_err, h_pop_d;
  logic [H2D_AW:0] h_head_end;
  logic         h_retire;
  always_ff @(posedge clk) begin
    if (h_stv) begin
      h_done[h_std[IW-1:0]] <= 1'b1;
      h_errb[h_std[IW-1:0]] <= !h_std[8];
    end
    if (h_retire) h_done[h_head_id] <= 1'b0;
    if (rst) h_done <= '0;
  end

  // consumer: read the landing ring in order, prefetch into an 8-deep output FIFO
  logic [3:0]  hr_infl;            // reads in the 3-cycle RAM pipeline
  logic [3:0]  ho_cnt;
  logic [2:0]  hr_v;
  logic [2:0]  hr_last, hr_err;
  logic [31:0] hc_left;            // beats left in the consumer's current request
  logic        hc_act;
  logic [257:0] ho_dout;
  logic        ho_empty;
  wire         hr_credit = ({1'b0, ho_cnt} + {1'b0, hr_infl}) < 5'd8;
  wire         h_avail   = (h_issued != h_retired) && h_head_done && !h_pop_d && (h_srp != h_head_end);
  wire         hr_issue  = hc_act && h_avail && hr_credit;
  wire         hr_lastb  = (hc_left == 32'd1);
  assign h_retire = hr_issue && ((h_srp + 1'b1) == h_head_end);
  assign hc_pop   = !hc_act && !hc_empty;
  assign lr_a     = h_srp[H2D_AW-1:0];
  always_ff @(posedge clk) begin
    h_head_done <= h_done[h_head_id];
    h_head_err  <= h_errb[h_head_id];
    h_head_end  <= h_end[h_retired[$clog2(MAX_INFL)-1:0]];
    h_pop_d     <= h_retire;
    hr_v    <= {hr_v[1:0], hr_issue};
    hr_last <= {hr_last[1:0], hr_issue && hr_lastb};
    hr_err  <= {hr_err[1:0], h_head_err};
    hr_infl <= hr_infl + (hr_issue ? 4'd1 : 4'd0) - (hr_v[2] ? 4'd1 : 4'd0);
    if (hc_pop) begin
      hc_left <= hc_dout;
      hc_act  <= (hc_dout != 32'd0);
    end else if (hr_issue) begin
      hc_left <= hc_left - 32'd1;
      if (hr_lastb) hc_act <= 1'b0;
    end
    if (hr_issue) h_srp <= h_srp + 1'b1;
    if (h_retire) h_retired <= h_retired + 1'b1;
    if (rst) begin
      hr_v      <= 3'b000;
      hr_infl   <= 4'd0;
      hc_act    <= 1'b0;
      h_srp     <= '0;
      h_retired <= '0;
      h_pop_d   <= 1'b0;
    end
  end
  tf_sfifo #(.W(258), .D(8)) u_ho (
    .clk(clk), .rst(rst), .push(hr_v[2]), .din({hr_err[2], hr_last[2], lr_q}),
    .pop(h2d_out_valid && h2d_out_ready), .dout(ho_dout), .empty(ho_empty), .full(), .count(ho_cnt)
  );
  assign h2d_out_valid = !ho_empty;
  assign h2d_out_data  = ho_dout[255:0];
  assign h2d_out_last  = ho_dout[256];
  assign h2d_out_err   = ho_dout[257];
  assign h2d_idle = hq_empty && (hi_st == HI_IDLE) && hc_empty && !hc_act && (h_issued == h_retired)
                    && (hr_infl == 4'd0) && ho_empty;

  // ===========================================================================================
  // D2H: request, packer -> staging RAM -> segment records -> write descriptors
  // ===========================================================================================
  // ---- packer ----
  typedef enum logic [2:0] {P_IDLE, P_ROW, P_ROW2, P_RUN, P_FLUSH, P_DRAIN} p_e;
  p_e          p_st;
  logic [63:0] p_row_addr;         // host address of the current row start
  logic [31:0] p_row_dw, p_stride;
  logic [15:0] p_rows_left;
  logic [31:0] p_left;             // dwords left in the current row
  logic [D2H_AW:0] p_beat;         // staging beat being assembled (free-running, wraps at 2*DB)
  logic [2:0]  p_lane;             // next free lane in p_buf
  logic [255:0] p_buf;
  logic        p_got_last;         // `last` already consumed for this request
  // current segment (row x host page)
  logic [63:0] s_haddr;
  logic [15:0] s_spos;             // staging byte offset of the segment start
  logic [10:0] s_dw;               // dwords so far (<= 1024)
  // staging writes
  logic        sw_v;
  logic [D2H_AW-1:0] sw_a;
  logic [255:0] sw_d;
  // segment record FIFO -> issue
  logic        sg_push;
  logic [63:0] sg_haddr;
  logic [15:0] sg_spos;
  logic [10:0] sg_dw;
  logic [D2H_AW:0] sg_end;
  logic [D2H_AW+91:0] sg_dout;
  logic        sg_empty, sg_full, sg_pop;
  logic [4:0]  sg_cnt;
  // release pointer (staging beats before it are free)
  logic [D2H_AW:0] d_rel;
  logic        p_room;

  wire [3:0]  pn      = (d2h_in_nw > 4'd8) ? 4'd8 : d2h_in_nw;
  wire [4:0]  p_tot   = {2'b00, p_lane} + {1'b0, pn};
  wire        p_full  = (p_tot >= 5'd8);
  wire        p_pgend = (p_beat[6:0] == 7'h7F);          // beat p_beat is the last of a 4 KiB page
  wire        p_rowend = (p_left <= 32'(pn));
  logic [255:0] p_rot, p_merged;
  always_comb begin
    for (int j = 0; j < 8; j++) begin
      p_rot[32*j +: 32]    = d2h_in_data[32*((j - int'(p_lane)) & 7) +: 32];
      p_merged[32*j +: 32] = (j < int'(p_lane)) ? p_buf[32*j +: 32] : p_rot[32*j +: 32];
    end
  end
  assign d2h_req_ready = (p_st == P_IDLE);
  assign d2h_in_ready  = (p_st == P_RUN && p_room && !sg_full) || p_st == P_DRAIN;

  // next row: staging beat with the row's 4 KiB phase, at or after p_beat
  wire [6:0]  p_phase  = p_row_addr[11:5];
  wire [D2H_AW:0] p_beat_al = p_beat + (D2H_AW+1)'(7'(p_phase - p_beat[6:0]));

  always_ff @(posedge clk) begin
    sw_v    <= 1'b0;
    sg_push <= 1'b0;
    p_room  <= ((D2H_AW+1)'(p_beat - d_rel) + (D2H_AW+1)'(2)) <= (D2H_AW+1)'(DB);
    case (p_st)
      P_IDLE: if (d2h_req_valid) begin
        p_row_addr  <= d2h_req_addr;
        p_row_dw    <= d2h_req_row_dw;
        p_stride    <= d2h_req_stride;
        p_rows_left <= d2h_req_rows;
        p_got_last  <= 1'b0;
        p_st        <= (d2h_req_rows == 16'd0 || d2h_req_row_dw == 32'd0) ? P_DRAIN : P_ROW;
      end
      P_ROW: begin                         // align to the row's 4 KiB phase
        p_beat <= p_beat_al;
        p_st   <= P_ROW2;
      end
      P_ROW2: begin
        p_lane  <= p_row_addr[4:2];
        p_left  <= p_row_dw;
        s_haddr <= p_row_addr;
        s_spos  <= {p_beat[D2H_AW-1:0], p_row_addr[4:2], 2'b00};
        s_dw    <= 11'd0;
        p_st    <= P_RUN;
      end
      P_RUN: if (d2h_in_valid && d2h_in_ready) begin
        if (d2h_in_last) p_got_last <= 1'b1;
        if (p_full) begin
          sw_v   <= 1'b1;
          sw_a   <= p_beat[D2H_AW-1:0];
          sw_d   <= p_merged;
          p_beat <= p_beat + 1'b1;
          p_buf  <= p_rot;
          p_lane <= 3'(p_tot - 5'd8);
        end else begin
          p_buf  <= p_merged;
          p_lane <= 3'(p_tot);
        end
        p_left <= p_rowend ? 32'd0 : (p_left - 32'(pn));
        if (p_full && p_pgend) begin
          // page boundary inside / at the end of this beat: close the segment there
          sg_push  <= 1'b1;
          sg_haddr <= s_haddr;
          sg_spos  <= s_spos;
          // dwords of this input beat that land in the closed (full) staging beat: 8 - p_lane
          // (WP-2.2b timing: from registers only, the input beat's word count is not in the sum)
          sg_dw    <= s_dw + 11'(5'd8 - {2'b00, p_lane});
          sg_end   <= p_beat + 1'b1;
          // the closed segment ends at a staging page end = a host page end (staging byte S ==
          // host byte D mod 4096): the next one starts on the next host page
          s_haddr  <= {s_haddr[63:12] + 52'd1, 12'd0};
          s_spos   <= {(p_beat[D2H_AW-1:0] + 1'b1), 5'd0};
          s_dw     <= 11'(p_tot - 5'd8);
        end else begin
          s_dw     <= s_dw + 11'(pn);
        end
        if (p_rowend || d2h_in_last) p_st <= P_FLUSH;
      end
      P_FLUSH: begin                       // write the partial beat, close the row's last segment
        if (p_lane != 3'd0) begin
          sw_v   <= 1'b1;
          sw_a   <= p_beat[D2H_AW-1:0];
          sw_d   <= p_buf;
          p_beat <= p_beat + 1'b1;
        end
        if (s_dw != 11'd0) begin
          sg_push  <= 1'b1;
          sg_haddr <= s_haddr;
          sg_spos  <= s_spos;
          sg_dw    <= s_dw;
          sg_end   <= p_beat + ((p_lane != 3'd0) ? 1'b1 : 1'b0);
        end
        p_lane      <= 3'd0;
        p_rows_left <= p_rows_left - 16'd1;
        p_row_addr  <= p_row_addr + {32'd0, p_stride};
        if (p_got_last) p_st <= P_IDLE;
        else if (p_rows_left == 16'd1) p_st <= P_DRAIN;
        else p_st <= P_ROW;
      end
      P_DRAIN: if (d2h_in_valid && d2h_in_last) p_st <= P_IDLE;   // drop beats past the last row
      default: p_st <= P_IDLE;
    endcase
    if (rst) begin
      p_st    <= P_IDLE;
      p_beat  <= '0;
      p_lane  <= 3'd0;
      sw_v    <= 1'b0;
      sg_push <= 1'b0;
      p_room  <= 1'b0;
    end
  end

  logic [D2H_AW-1:0] sr_a;
  logic [255:0]      sr_q;
  tf_ram_2c #(.W(256), .AW(D2H_AW), .LAT(3)) u_stage (.clk(clk), .we(sw_v), .waddr(sw_a), .wdata(sw_d), .raddr(sr_a), .rdata(sr_q));

  tf_sfifo #(.W(D2H_AW + 92), .D(16)) u_sg (
    .clk(clk), .rst(rst), .push(sg_push), .din({sg_end, sg_dw, sg_spos, sg_haddr}), .pop(sg_pop), .dout(sg_dout),
    .empty(sg_empty), .full(), .count(sg_cnt)
  );
  assign sg_full = (sg_cnt >= 5'd14);      // headroom for the pushes already in the pipeline

  // ---- write-descriptor issue ----
  typedef enum logic [2:0] {DI_IDLE, DI_LOOK, DI_LOOKW, DI_PREP, DI_ISSUE} di_e;
  di_e         di_st;
  logic [63:0] di_haddr, di_bus;
  logic [15:0] di_spos;
  logic [10:0] di_dw;
  logic [D2H_AW:0] di_end;
  logic [IW:0] d_issued, d_retired;
  logic [2:0]  d_rq;
  logic [1:0]  d_cool;
  logic        d_rec_ok;
  logic [D2H_AW:0] d_end [MAX_INFL];
  logic [(1<<IW)-1:0] d_done;
  logic        d_stv;
  logic [31:0] d_std;
  always_ff @(posedge clk) begin
    d_stv <= wr_st_valid && !rst;
    d_std <= wr_st_data;
  end
  wire d_can_issue = d_rq[2] && (d_cool == 2'd0) && d_rec_ok;
  assign wr_desc_valid = (di_st == DI_ISSUE) && d_can_issue;
  assign sg_pop = (di_st == DI_IDLE) && !sg_empty;
  assign dt_idx = di_haddr[27:22];
  always_ff @(posedge clk) begin
    d_rq <= {d_rq[1:0], wr_desc_ready};
    if (d_cool != 2'd0) d_cool <= d_cool - 2'd1;
    d_rec_ok <= (IW+1)'(d_issued - d_retired) < (IW+1)'(MAX_INFL);
    case (di_st)
      DI_IDLE: if (sg_pop) begin
        di_haddr <= sg_dout[63:0];
        di_spos  <= sg_dout[79:64];
        di_dw    <= sg_dout[90:80];
        di_end   <= sg_dout[91 +: D2H_AW + 1];
        di_st    <= DI_LOOK;
      end
      DI_LOOK:  di_st <= DI_LOOKW;
      DI_LOOKW: begin
        di_st <= DI_PREP;
      end
      DI_PREP: begin
        di_bus <= di_haddr[63] ? (dt_q + {42'd0, di_haddr[21:0]}) : di_haddr;
        di_st  <= DI_ISSUE;
      end
      DI_ISSUE: if (d_can_issue) begin
        d_cool   <= 2'd3;
        d_issued <= d_issued + 1'b1;
        d_end[d_issued[$clog2(MAX_INFL)-1:0]] <= di_end;
        di_st    <= DI_IDLE;
      end
      default: di_st <= DI_IDLE;
    endcase
    if (rst) begin
      di_st    <= DI_IDLE;
      d_rq     <= 3'd0;
      d_cool   <= 2'd0;
      d_issued <= '0;
      d_rec_ok <= 1'b0;
    end
  end
  assign wr_desc_data = {6'd0, 1'b0, 1'b0, d_issued[IW-1:0], 18'(di_dw), di_bus, {48'd0, di_spos}};

  // write status -> retire in order -> release staging beats
  wire [IW-1:0] d_head_id = d_retired[IW-1:0];
  logic         d_head_done, d_pop_d;
  wire          d_retire = (d_issued != d_retired) && d_head_done && !d_pop_d;
  always_ff @(posedge clk) begin
    if (d_stv) d_done[d_std[IW-1:0]] <= 1'b1;
    if (d_retire) begin
      d_done[d_head_id] <= 1'b0;
      d_retired <= d_retired + 1'b1;
      d_rel     <= d_end[d_retired[$clog2(MAX_INFL)-1:0]];
    end
    d_head_done <= d_done[d_head_id];
    d_pop_d     <= d_retire;
    if (rst) begin
      d_done    <= '0;
      d_retired <= '0;
      d_rel     <= '0;
      d_pop_d   <= 1'b0;
    end
  end
  assign d2h_idle = (p_st == P_IDLE) && sg_empty && !sg_push && (di_st == DI_IDLE) && (d_issued == d_retired);

  // ---- dma_wr_master read slave: 4-entry burst command FIFO -> beat addresses -> RAM ----
  (* ramstyle = "logic" *) logic [D2H_AW-1:0] wc_a [4];
  (* ramstyle = "logic" *) logic [4:0]        wc_n [4];
  logic [1:0]  wc_wp, wc_rp;
  logic [2:0]  wc_used;
  logic [4:0]  wb_rem;
  logic [D2H_AW-1:0] wb_cur;
  logic [3:0]  wv;
  wire         wc_push = wrm_read && !wrm_waitrequest;
  wire         wc_pop  = (wc_used != 3'd0) && (wb_rem == 5'd0 || wb_rem == 5'd1);
  assign wrm_waitrequest = (wc_used == 3'd4);
  always_ff @(posedge clk) begin
    if (wc_push) begin
      wc_a[wc_wp] <= wrm_address[D2H_AW+4:5];
      wc_n[wc_wp] <= (wrm_burstcount == 5'd0) ? 5'd1 : wrm_burstcount;
      wc_wp       <= wc_wp + 2'd1;
    end
    if (wc_pop) wc_rp <= wc_rp + 2'd1;
    wc_used <= wc_used + {2'd0, wc_push} - {2'd0, wc_pop};
    wv <= {wv[2:0], 1'b0};
    if (wb_rem != 5'd0) begin
      wv[0] <= 1'b1;
      sr_a  <= wb_cur;
      if (wc_pop) begin
        wb_cur <= wc_a[wc_rp];
        wb_rem <= wc_n[wc_rp];
      end else begin
        wb_cur <= wb_cur + 1'b1;
        wb_rem <= wb_rem - 5'd1;
      end
    end else if (wc_pop) begin
      wv[0]  <= 1'b1;
      sr_a   <= wc_a[wc_rp];
      wb_cur <= wc_a[wc_rp] + 1'b1;
      wb_rem <= wc_n[wc_rp] - 5'd1;
    end
    if (rst) begin
      wc_wp   <= 2'd0;
      wc_rp   <= 2'd0;
      wc_used <= 3'd0;
      wb_rem  <= 5'd0;
      wv      <= 4'd0;
    end
  end
  // sr_a registered at wv[0]; RAM data 3 cycles later
  always_ff @(posedge clk) begin
    wrm_readdatavalid <= wv[3];
    wrm_readdata      <= sr_q;
    if (rst) wrm_readdatavalid <= 1'b0;
  end

  // ===========================================================================================
  // TXS writer
  // ===========================================================================================
  typedef enum logic [2:0] {T_IDLE, T_LOOK, T_LOOKW, T_PREP, T_WR, T_WAIT} t_e;
  t_e          t_st;
  logic [63:0] t_addr, t_base;
  logic [2:0]  t_ndw, t_k;
  logic [127:0] t_data;
  assign rec_ready = (t_st == T_IDLE);
  assign tt_idx = t_addr[27:22];
  wire [1:0] t_dw = (t_k == t_ndw - 3'd1) ? 2'd0 : 2'(t_k + 3'd1);   // dwords 1..n-1, then 0
  always_ff @(posedge clk) begin
    case (t_st)
      T_IDLE: if (rec_valid) begin
        t_addr <= rec_addr;
        t_ndw  <= (rec_ndw == 3'd0) ? 3'd1 : rec_ndw;
        t_data <= rec_data;
        t_k    <= 3'd0;
        t_st   <= T_LOOK;
      end
      T_LOOK:  t_st <= T_LOOKW;
      T_LOOKW: t_st <= T_PREP;
      T_PREP: begin
        t_base <= t_addr[63] ? (tt_q + {42'd0, t_addr[21:0]}) : t_addr;
        t_st   <= T_WR;
      end
      T_WR: begin
        txs_write     <= 1'b1;
        txs_address   <= t_base + {60'd0, t_dw, 2'b00};
        txs_writedata <= t_data[32*t_dw +: 32];
        t_st          <= T_WAIT;
      end
      T_WAIT: if (!txs_waitrequest) begin
        txs_write <= 1'b0;
        if (t_k == t_ndw - 3'd1) t_st <= T_IDLE;
        else begin
          t_k  <= t_k + 3'd1;
          t_st <= T_WR;
        end
      end
      default: t_st <= T_IDLE;
    endcase
    if (rst) begin
      t_st      <= T_IDLE;
      txs_write <= 1'b0;
    end
  end
  assign txs_chipselect = txs_write;
  assign txs_byteenable = 4'hF;
  assign txs_burstcount = 5'd1;
  assign txs_read       = 1'b0;
  assign txs_idle       = (t_st == T_IDLE);

  // ---- perf ----
  always_ff @(posedge clk) begin
    if (rd_desc_valid) st_h2d_desc <= st_h2d_desc + 32'd1;
    if (wr_desc_valid) st_d2h_desc <= st_d2h_desc + 32'd1;
    if (rst) begin
      st_h2d_desc <= 32'd0;
      st_d2h_desc <= 32'd0;
    end
  end

`ifndef SYNTHESIS
  always_ff @(posedge clk) if (!rst) begin
    if (d2h_in_valid && d2h_in_ready && p_st == P_RUN && d2h_in_nw > 4'd8) $error("%m: d2h_in_nw > 8");
    if (d2h_in_valid && d2h_in_ready && p_st == P_RUN && !p_rowend && 32'(pn) > p_left) $error("%m: beat straddles a row");
    if (h_stv && !h_std[8]) $display("%m: read DMA status with done = 0 (ID %0d)", h_std[7:0]);
  end
`endif
endmodule

`default_nettype wire
