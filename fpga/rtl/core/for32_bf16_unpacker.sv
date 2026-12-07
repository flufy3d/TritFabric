// TritFabric WP-2.2a - lossless FOR-32 BF16 stream unpacker (fpga/spec section 4.1, bit-exact to
// fpga_packer.cpp unpack_rows).
//
// Region (one channel slice of R rows):
//   words [0, D), D = ceil((R + 1) / 18): u32 directory, entry r = bit offset of row r in the
//                 stream, entry R = total bits, unused entries 0
//   words [D, D + S): LSB-first bit stream (bit p = bit p % 576 of data word p / 576)
//   block: min_exp[7:0] | width_k[11:8] | 32 x raw{sign, mant7} (8 b) | 32 x delta (k b)
//          bf16[i] = {raw[i][7], min_exp + delta[i], raw[i][6:0]}   (8-bit exponent add, wraps)
// Rows are visited in order; each row is decoded n_tok times (token-serial FP lanes), every pass
// restarting at its directory offset while the ring still holds the row (the row's words are
// released after its last pass). Block lengths are 268 + 32k bits (nibble aligned, <= 524), so a
// block always lies inside two consecutive words of the local word buffer.
// Checks: err_decode = width_k > 8 | unused directory entry != 0 | row end != next row start |
//         stream starved; err_count = word_count != D + ceil(total_bits / 576).
// Throughput: one 32-weight block per cycle (walker loop = nibble select + 10-bit add).

`default_nettype none

module for32_bf16_unpacker #(
  parameter int MAX_ROWS = 4095
) (
  input  wire logic          clk,
  input  wire logic          rst_n,
  input  wire logic          start,
  input  wire logic [24:0]   n_rows,
  input  wire logic [15:0]   blocks_per_row,   // K / 32
  input  wire logic [6:0]    n_tok,
  input  wire logic [31:0]   ring_base,
  input  wire logic [31:0]   word_count,
  output logic               busy,
  output logic               err_decode,
  output logic               err_count,
  // ring
  input  wire logic [31:0]   avail,
  output logic               win_req,
  output logic [31:0]        win_base,
  input  wire logic          win_valid,
  input  wire logic [2303:0] win_data,
  output logic [31:0]        rel,
  // block stream
  output logic               blk_valid,
  output logic [511:0]       blk_bf16,         // weight i at [16i +: 16]
  output logic [15:0]        blk_idx,          // block within the row
  output logic [24:0]        blk_row,
  output logic [5:0]         blk_tok,
  output logic               blk_first,
  output logic               blk_last,
  output logic               rows_done         // pulse: every (row, token) pass emitted
);
  import tf_core_pkg::*;
  localparam int DW = $clog2(MAX_ROWS + 1);
  localparam int FQ = 8;                       // local word buffer depth

  typedef enum logic [2:0] {S_IDLE, S_DIR, S_DIRW, S_ROW, S_PASS, S_NEXT, S_FIN} st_e;
  st_e st;

  // ---- directory RAM (entries 0..R) ------------------------------------------------------------
  logic          dir_we;
  logic [DW-1:0] dir_wa, dir_ra;
  logic [31:0]   dir_wd, dir_rd;
  tf_sdp_ram #(.W(32), .D(1 << DW)) u_dir (
    .clk(clk), .we(dir_we), .waddr(dir_wa), .wdata(dir_wd), .re(1'b1), .raddr(dir_ra), .rdata(dir_rd)
  );

  logic [15:0]  d_words, dw_i;
  logic [31:0]  dir_n;            // directory entries processed
  logic [575:0] dir_word;
  logic [4:0]   dir_e;
  logic         dir_busy;         // writing the 18 entries of the latest directory word
  logic         dir_pend;         // directory word requested, not yet returned
  logic [24:0]  row;
  logic [5:0]   tok;
  logic [31:0]  row_start, row_end;
  logic [2:0]   rd_ph;

  // ---- local word buffer ---------------------------------------------------------------------
  logic [575:0] fq [FQ];
  logic [3:0]   fq_cnt;           // buffered words
  logic [31:0]  fq_next;          // next data word to request
  logic [31:0]  fq_end;           // one past the last data word of this pass
  logic [2:0]   fq_infl;          // requested words not yet returned
  logic [9:0]   p;                // bit position in fq[0]
  logic [15:0]  nblk;             // blocks emitted in this pass
  logic         walk;

  wire [31:0] data_ring0 = ring_base + 32'(d_words);

  // ---- window requests -------------------------------------------------------------------------
  logic        req_dir, req_data, req_ok;
  logic [31:0] req_word;
  logic [2:0]  req_span;
  always_comb begin
    req_dir  = (st == S_DIR) && !dir_busy && !dir_pend;
    req_data = walk && (fq_infl == 3'd0) && (fq_next != fq_end) && (fq_cnt <= 4'(FQ - 4));
    req_word = req_dir ? ring_base + 32'(dw_i) : data_ring0 + fq_next;
    if (req_dir) req_span = 3'd1;
    else req_span = ((fq_end - fq_next) >= 32'd4) ? 3'd4 : 3'(fq_end - fq_next);
    req_ok   = (req_dir || req_data) && ($signed(avail - (req_word + 32'(req_span))) >= 0);
  end
  assign win_req  = req_ok;
  assign win_base = req_word;

  logic [1:0] rsp_dir, rsp_data;
  logic [2:0] rsp_n0, rsp_n1;
  always_ff @(posedge clk) begin
    rsp_dir  <= {rsp_dir[0], req_ok & req_dir};
    rsp_data <= {rsp_data[0], req_ok & req_data};
    rsp_n0   <= req_span;
    rsp_n1   <= rsp_n0;
    if (!rst_n) begin
      rsp_dir  <= 2'b00;
      rsp_data <= 2'b00;
    end
  end

  // ---- walker ----------------------------------------------------------------------------------
  wire [1151:0] pair  = {fq[1], fq[0]};
  wire [3:0]    kk    = pair[(p + 10'd8) +: 4];
  wire          k_bad = (kk > 4'd8);
  wire [10:0]   blen  = k_bad ? 11'd524 : (11'd268 + {2'b00, kk, 5'd0});
  wire [10:0]   p_n   = {1'b0, p} + blen;            // <= 1099
  wire          final_words = (fq_next == fq_end) && (fq_infl == 3'd0);
  wire          have  = (fq_cnt >= 4'd2) || ((fq_cnt == 4'd1) && final_words);
  wire          step  = (st == S_PASS) && walk && have;
  wire          starve = (st == S_PASS) && walk && (fq_cnt == 4'd0) && final_words;
  wire          pass_last = (nblk == blocks_per_row - 16'd1);
  wire [31:0]   head_word = fq_next - 32'(fq_infl) - 32'(fq_cnt);   // data index of fq[0]

  logic          dv;
  logic [1151:0] dpair;
  logic [9:0]    dp;
  logic [15:0]   didx;
  logic [24:0]   drow;
  logic [5:0]    dtok;

  always_ff @(posedge clk) begin
    dv        <= 1'b0;
    dir_we    <= 1'b0;
    rows_done <= 1'b0;

    // ---- control FSM ----
    case (st)
      S_IDLE: if (start) begin
        d_words    <= 16'(({7'd0, n_rows} + 32'd18) / 32'd18);    // ceil((R + 1) / 18)
        dw_i       <= 16'd0;
        dir_n      <= 32'd0;
        err_decode <= 1'b0;
        err_count  <= 1'b0;
        rel        <= ring_base;
        st         <= S_DIR;
      end
      S_DIR: if (req_ok) begin
        dw_i <= dw_i + 16'd1;
        if (dw_i == d_words - 16'd1) st <= S_DIRW;
      end
      S_DIRW: if (!dir_busy && !dir_pend && rsp_dir == 2'b00) begin
        row    <= 25'd0;
        tok    <= 6'd0;
        rd_ph  <= 3'd0;
        dir_ra <= DW'(n_rows);                     // sentinel first
        st     <= S_ROW;
      end
      S_ROW: begin
        rd_ph <= rd_ph + 3'd1;
        case (rd_ph)
          3'd0: dir_ra <= DW'(row);
          3'd1: begin
            dir_ra <= DW'(row + 25'd1);
            if (row == 25'd0 && tok == 6'd0 && word_count != 32'(d_words) + ((dir_rd + 32'd575) / 32'd576))
              err_count <= 1'b1;                   // dir_rd = dir[R] = total bits
          end
          3'd2: row_start <= dir_rd;
          3'd3: row_end <= dir_rd;
          default: begin
            fq_next <= row_start / 32'd576;
            // clamp to the region so a corrupt directory starves (error) instead of hanging
            fq_end  <= (((row_end + 32'd575) / 32'd576) > (word_count - 32'(d_words))) ?
                       (word_count - 32'(d_words)) : ((row_end + 32'd575) / 32'd576);
            fq_cnt  <= 4'd0;
            p       <= 10'(row_start % 32'd576);
            nblk    <= 16'd0;
            walk    <= (row < n_rows);
            st      <= (row < n_rows) ? S_PASS : S_FIN;
          end
        endcase
      end
      S_PASS: begin
        if (step) begin
          dv    <= 1'b1;
          dpair <= pair;
          dp    <= p;
          didx  <= nblk;
          drow  <= row;
          dtok  <= tok;
          if (k_bad) err_decode <= 1'b1;
          nblk  <= nblk + 16'd1;
          if (pass_last) begin
            walk <= 1'b0;
            if (head_word * 32'd576 + 32'(p_n) != row_end) err_decode <= 1'b1;
            st <= S_NEXT;
          end
        end else if (starve) begin
          err_decode <= 1'b1;
          walk <= 1'b0;
          st <= S_NEXT;
        end
      end
      S_NEXT: if (fq_infl == 3'd0 && rsp_data == 2'b00) begin
        if (tok == 6'(n_tok - 7'd1)) begin
          tok <= 6'd0;
          row <= row + 25'd1;
          rel <= data_ring0 + (row_end / 32'd576);  // word holding the next row's first bit
        end else begin
          tok <= tok + 6'd1;
        end
        rd_ph <= 3'd0;
        st    <= S_ROW;
      end
      S_FIN: begin
        rel       <= ring_base + word_count;
        rows_done <= 1'b1;
        st        <= S_IDLE;
      end
      default: st <= S_IDLE;
    endcase

    // ---- directory: one word at a time, 18 entries written over 18 cycles ----
    if (req_ok && req_dir) dir_pend <= 1'b1;
    if (rsp_dir[1]) begin
      dir_pend <= 1'b0;
      dir_word <= win_data[575:0];
      dir_e    <= 5'd0;
      dir_busy <= 1'b1;
    end else if (dir_busy) begin
      dir_e <= dir_e + 5'd1;
      if (dir_e == 5'd17) dir_busy <= 1'b0;
      dir_n <= dir_n + 32'd1;
      if (dir_n <= 32'(n_rows)) begin
        dir_we <= 1'b1;
        dir_wa <= DW'(dir_n);
        dir_wd <= dir_word[32*dir_e +: 32];
      end else if (dir_word[32*dir_e +: 32] != 32'd0) begin
        err_decode <= 1'b1;
      end
    end

    // ---- word buffer: pop on word crossing, push window responses ----
    begin
      logic [3:0] cnt_n;
      cnt_n = fq_cnt;
      if (step) p <= (p_n >= 11'd576) ? 10'(p_n - 11'd576) : p_n[9:0];
      if (step && (p_n >= 11'd576)) begin
        for (int i = 0; i < FQ - 1; i++) fq[i] <= fq[i+1];
        cnt_n = cnt_n - 4'd1;
      end
      if (rsp_data[1]) begin
        for (int j = 0; j < 4; j++)
          if (3'(j) < rsp_n1) fq[cnt_n + 4'(j)] <= win_data[576*j +: 576];
        cnt_n = cnt_n + 4'(rsp_n1);
      end
      if (!(st == S_ROW && rd_ph == 3'd4)) fq_cnt <= cnt_n;
    end
    if (req_ok && req_data) fq_next <= fq_next + 32'(req_span);
    fq_infl <= fq_infl + ((req_ok && req_data) ? req_span : 3'd0) - (rsp_data[1] ? rsp_n1 : 3'd0);

    if (!rst_n) begin
      st         <= S_IDLE;
      walk       <= 1'b0;
      fq_cnt     <= 4'd0;
      fq_infl    <= 3'd0;
      dir_busy   <= 1'b0;
      dir_pend   <= 1'b0;
      err_decode <= 1'b0;
      err_count  <= 1'b0;
      rel        <= 32'd0;
      dv         <= 1'b0;
      dir_we     <= 1'b0;
      rows_done  <= 1'b0;
    end
  end

  // ---- block decode (2 stages) ------------------------------------------------------------------
  logic [523:0] blk;
  assign blk = 524'(dpair >> dp);
  logic         e_v;
  logic [523:0] e_blk;
  logic [15:0]  e_idx;
  logic [24:0]  e_row;
  logic [5:0]   e_tok;
  always_ff @(posedge clk) begin
    e_v   <= dv;
    e_blk <= blk;
    e_idx <= didx;
    e_row <= drow;
    e_tok <= dtok;
    if (!rst_n) e_v <= 1'b0;
  end
  logic [511:0] bf;
  always_comb begin
    logic [7:0] mn, raw, dl, ex;
    logic [3:0] k;
    mn = e_blk[7:0];
    k  = e_blk[11:8];
    for (int i = 0; i < 32; i++) begin
      raw = e_blk[12 + 8*i +: 8];
      dl  = 8'd0;
      for (int kw = 1; kw <= 8; kw++)
        if (k == 4'(kw))
          for (int b = 0; b < kw; b++) dl[b] = e_blk[268 + kw*i + b];
      ex = mn + dl;
      bf[16*i +: 16] = {raw[7], ex, raw[6:0]};
    end
  end
  always_ff @(posedge clk) begin
    blk_valid <= e_v;
    blk_bf16  <= bf;
    blk_idx   <= e_idx;
    blk_row   <= e_row;
    blk_tok   <= e_tok;
    blk_first <= (e_idx == 16'd0);
    blk_last  <= (e_idx == blocks_per_row - 16'd1);
    if (!rst_n) blk_valid <= 1'b0;
  end

  assign busy = (st != S_IDLE) || dv || e_v || blk_valid;
endmodule

`default_nettype wire
