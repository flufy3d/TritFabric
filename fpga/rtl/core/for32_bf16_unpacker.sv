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
// Throughput: one 32-weight block per cycle. Walker loop (WP-2.2b timing): blocks are 268 + 32k
// bits, so every block / row start is nibble aligned and p < 576: the width nibble is a 144:1
// select by p[9:2], and the next position for each of the 16 nibble values is computed from p in
// parallel (loop = 144:1 select -> 16:1 select). A row start that is not nibble aligned is a
// decode error.
// No dividers (WP-2.2b timing closure): x / 576 = (x >> 6) / 9 and (R + 1 + 17) / 18 use one
// shared registered reciprocal product floor(y * 14913081 / 2^k) (k = 27: / 9 exact for
// y < 2^26; k = 28: / 18 exact for y < 2^26); a row's offsets take 7 directory phases.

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
  // local word buffer depth: 12 words = 2 window requests in flight on top of 4 buffered words, so
  // the walker is not starved by the WIN_LAT-cycle window latency (WP-2.2b; was 8 with a 2-cycle
  // window; 16 gives the same cycle counts on the golden vectors)
  localparam int FQ = 12;

  typedef enum logic [2:0] {S_IDLE, S_INIT, S_DIR, S_DIRW, S_ROW, S_PASS, S_NEXT, S_FIN} st_e;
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
  // shared reciprocal multiplier: mul_p = mul_x * ceil(2^27 / 9), result one cycle after mul_x
  logic [25:0]  mul_x;
  logic [49:0]  mul_p;
  wire  [31:0]  q9  = 32'(mul_p >> 27);       // floor(mul_x / 9)
  wire  [31:0]  q18 = 32'(mul_p >> 28);       // floor(mul_x / 18)
  always_ff @(posedge clk) mul_p <= mul_x * 50'd14913081;
  logic         ini;
  logic [31:0]  wc_data;          // word_count - d_words (data words of the region)
  logic [31:0]  r_qs, r_qe, r_qe2;  // row_start / 576, ceil(row_end / 576) (clamped), row_end / 576
  logic [9:0]   r_p;              // row_start % 576
  logic         ck_v;             // end-of-row check pending (one cycle after the last block)
  logic [31:0]  ck_hw;

  // ---- local word buffer ---------------------------------------------------------------------
  logic [575:0] fq [FQ];
  logic [4:0]   fq_cnt;           // buffered words
  logic [31:0]  fq_next;          // next data word to request
  logic [31:0]  left;             // data words of this pass not yet requested (fq_end - fq_next)
  logic         left_z;           // left == 0
  logic [31:0]  dnext;            // ring word of the next data word to request (data_ring0 + fq_next)
  logic signed [31:0] droom;      // avail - dnext, registered (see the request logic)
  logic         walk_q;
  logic [4:0]   fq_infl;          // requested words not yet returned (<= FQ)
  logic [9:0]   p;                // bit position in fq[0]
  logic [15:0]  nblk;             // blocks emitted in this pass
  logic         walk;
  logic         pop_q;            // word crossing decided last cycle (applied to fq this cycle)
  wire [4:0]    fq_eff = fq_cnt - 5'(pop_q);             // buffered words as the walker sees them

  // ring base / word count / first data word, registered at start (WP-2.2b timing: ring_base
  // arrives through the core's tile arithmetic)
  logic [31:0] rb_q, wc_q, data_ring0;

  // ---- window requests -------------------------------------------------------------------------
  logic        req_dir, req_data, req_ok;
  logic [31:0] req_word;
  logic [2:0]  req_span;
  always_comb begin
    req_dir  = (st == S_DIR) && !dir_busy && !dir_pend;
    // requests overlap (the window returns RL cycles later): a new one is issued whenever
    // the buffered and the requested words leave room for 4 more
    // Data requests (WP-2.2b timing) are tested against registered state only: left = words of
    // the pass still to request, dnext = their ring word, droom = avail - dnext (one cycle stale,
    // and 4 words short in the cycle after a request = conservative; the first cycle of a pass is
    // skipped while droom catches up with the new dnext).
    req_data = walk && walk_q && !left_z && ((6'(fq_eff) + 6'(fq_infl)) <= 6'(FQ - 4));
    req_word = req_dir ? rb_q + 32'(dw_i) : dnext;
    if (req_dir) req_span = 3'd1;
    else req_span = (left[31:2] != 30'd0) ? 3'd4 : 3'(left[2:0]);
    if (req_dir) req_ok = ($signed(avail - (req_word + 32'd1)) >= 0);
    else req_ok = req_data && !droom[31] && (droom[30:0] >= 31'(req_span));
  end
  assign win_req  = req_ok;
  assign win_base = req_word;

  // responses return WIN_LAT cycles after the request (tf_core_pkg) and are used from a landing
  // register one cycle later (RL; WP-2.2b timing: the window bus has fanout 1 into wd_q, the
  // fan-out into the 12-entry word buffer starts next to it)
  localparam int RL = WIN_LAT + 1;
  logic [2303:0]      wd_q;
  always_ff @(posedge clk) wd_q <= win_data;
  logic [RL-1:0]      rsp_dir, rsp_data;
  logic [2:0]         rsp_n [RL];
  wire                rsp_dir_v  = rsp_dir[RL-1];
  wire                rsp_data_v = rsp_data[RL-1];
  wire  [2:0]         rsp_n1     = rsp_n[RL-1];
  always_ff @(posedge clk) begin
    rsp_dir  <= {rsp_dir[RL-2:0], req_ok & req_dir};
    rsp_data <= {rsp_data[RL-2:0], req_ok & req_data};
    rsp_n[0] <= req_span;
    for (int k = 1; k < RL; k++) rsp_n[k] <= rsp_n[k-1];
    if (!rst_n) begin
      rsp_dir  <= '0;
      rsp_data <= '0;
    end
  end

  // ---- walker ----------------------------------------------------------------------------------
  // Word crossings are applied to the buffer one cycle late (pop_q; WP-2.2b timing: the 12 x 576-bit
  // buffer no longer depends on the width nibble of the same cycle). While a pop is pending the
  // walker already reads one word further (pair1).
  // The width nibble kk of the block at p is a register (WP-2.2b timing): it is loaded once per
  // pass from the nibble at p + 8 (kload, one cycle), and every step loads the next block's width
  // from 9 candidates selected from p in parallel: the next block starts at p + 268 + 32 v,
  // v = min(kk, 8), so its nibble is at p + 276 + 32 v (<= 4 * 143 + 276 + 256 + 3 < 1152). The
  // loop is now kk -> 16:1 select -> p / pop_q, and p -> 144:1 select -> 18:1 select -> kk.
  wire [1151:0] pair0 = {fq[1], fq[0]};
  wire [1151:0] pair1 = {fq[2], fq[1]};
  logic [3:0]   kk;               // width nibble of the block at p
  logic         kk_ok;            // kk valid (loaded in this pass)
  logic [3:0]   kd0, kd1;         // nibble at p + 8 of pair0 / pair1
  logic [3:0]   kc0 [9], kc1 [9]; // nibble at p + 276 + 32 v of pair0 / pair1
  always_comb begin
    kd0 = pair0[8 +: 4];
    kd1 = pair1[8 +: 4];
    for (int v = 0; v < 9; v++) begin
      kc0[v] = pair0[276 + 32*v +: 4];
      kc1[v] = pair1[276 + 32*v +: 4];
    end
    for (int j = 0; j < 144; j++) if (p[9:2] == 8'(j)) begin
      kd0 = pair0[4*j + 8 +: 4];
      kd1 = pair1[4*j + 8 +: 4];
      for (int v = 0; v < 9; v++) begin
        kc0[v] = pair0[4*j + 276 + 32*v +: 4];
        kc1[v] = pair1[4*j + 276 + 32*v +: 4];
      end
    end
  end
  wire [3:0]    kv    = (kk > 4'd8) ? 4'd8 : kk;      // a bad width (error) walks as 524 bits
  wire [3:0]    kk_nx = pop_q ? kc1[kv] : kc0[kv];
  wire          k_bad = (kk > 4'd8);
  logic [9:0]   pc_next [16];                        // next p for each nibble value
  logic         pc_cross [16];                       // ... crossing into the next word
  always_comb begin
    for (int v = 0; v < 16; v++) begin
      logic [10:0] t;
      t = {1'b0, p} + ((v > 8) ? 11'd524 : 11'(268 + 32 * v));
      pc_cross[v] = (t >= 11'd576);
      pc_next[v]  = pc_cross[v] ? 10'(t - 11'd576) : t[9:0];
    end
  end
  wire          w_cross = pc_cross[kk];
  wire [9:0]    w_next  = pc_next[kk];
  wire          final_words = left_z && (fq_infl == 5'd0);
  wire          have  = (fq_eff >= 5'd2) || ((fq_eff == 5'd1) && final_words);
  wire          go    = (st == S_PASS) && walk && have;
  wire          kload = go && !kk_ok;
  wire          step  = go && kk_ok;
  wire          starve = (st == S_PASS) && walk && (fq_eff == 5'd0) && final_words;
  wire          pass_last = (nblk == blocks_per_row - 16'd1);
  wire [31:0]   head_word = fq_next - 32'(fq_infl) - 32'(fq_eff);   // data index of the walker's word

  logic          dv;
  logic [1727:0] dtri;            // {fq[2], fq[1], fq[0]} of the step cycle (captured every cycle)
  logic          dpop;            // pop_q of the step cycle: the block lies in {fq[2], fq[1]}
  logic [9:0]    dp;
  logic [15:0]   didx;
  logic [24:0]   drow;
  logic [5:0]    dtok;

  always_ff @(posedge clk) begin
    dv        <= 1'b0;
    dir_we    <= 1'b0;
    rows_done <= 1'b0;
    ck_v      <= 1'b0;

    // ---- control FSM ----
    case (st)
      S_IDLE: if (start) begin
        mul_x      <= {1'b0, n_rows} + 26'd18;                     // ceil((R + 1) / 18)
        ini        <= 1'b0;
        dw_i       <= 16'd0;
        dir_n      <= 32'd0;
        err_decode <= 1'b0;
        err_count  <= 1'b0;
        rel        <= ring_base;
        rb_q       <= ring_base;
        wc_q       <= word_count;
        st         <= S_INIT;
      end
      S_INIT: begin
        ini <= 1'b1;
        if (ini) begin
          d_words    <= 16'(q18);
          wc_data    <= wc_q - {16'd0, q18[15:0]};
          data_ring0 <= rb_q + {16'd0, q18[15:0]};
          st      <= S_DIR;
        end
      end
      S_DIR: if (req_ok) begin
        dw_i <= dw_i + 16'd1;
        if (dw_i == d_words - 16'd1) st <= S_DIRW;
      end
      S_DIRW: if (!dir_busy && !dir_pend && rsp_dir == '0) begin
        row    <= 25'd0;
        tok    <= 6'd0;
        rd_ph  <= 3'd0;
        dir_ra <= DW'(n_rows);                     // sentinel first
        st     <= S_ROW;
      end
      S_ROW: begin
        rd_ph <= rd_ph + 3'd1;
        // directory reads return 2 cycles after dir_ra; quotients 2 cycles after mul_x
        case (rd_ph)
          3'd0: dir_ra <= DW'(row);
          3'd1: begin
            dir_ra <= DW'(row + 25'd1);
            mul_x  <= 26'((dir_rd + 32'd575) >> 6);  // first visit: dir_rd = dir[R] = total bits
          end
          3'd2: begin
            row_start <= dir_rd;
            mul_x     <= 26'(dir_rd >> 6);
          end
          3'd3: begin
            row_end <= dir_rd;
            mul_x   <= 26'((dir_rd + 32'd575) >> 6);
            if (row == 25'd0 && tok == 6'd0 && wc_q != 32'(d_words) + q9)
              err_count <= 1'b1;
          end
          3'd4: begin
            mul_x <= 26'(dir_rd >> 6);                // dir_rd = row_end
            r_qs  <= q9;
          end
          3'd5: begin
            // clamp to the region so a corrupt directory starves (error) instead of hanging
            r_qe <= (q9 > wc_data) ? wc_data : q9;
            r_p  <= row_start[9:0] - {r_qs[0], 9'd0} - {r_qs[3:0], 6'd0};   // row_start - 576 r_qs
          end
          default: begin
            if (row < n_rows && r_p[1:0] != 2'b00) err_decode <= 1'b1;   // blocks are nibble aligned
            r_qe2   <= q9;
            fq_next <= r_qs;
            left    <= r_qe - r_qs;
            left_z  <= (r_qe == r_qs);
            dnext   <= data_ring0 + r_qs;
            fq_cnt  <= 5'd0;
            p       <= r_p;
            kk_ok   <= 1'b0;
            nblk    <= 16'd0;
            walk    <= (row < n_rows);
            st      <= (row < n_rows) ? S_PASS : S_FIN;
          end
        endcase
      end
      S_PASS: begin
        if (step) begin
          dv    <= 1'b1;
          dp    <= p;
          didx  <= nblk;
          drow  <= row;
          dtok  <= tok;
          if (k_bad) err_decode <= 1'b1;
          nblk  <= nblk + 16'd1;
          if (pass_last) begin
            walk  <= 1'b0;
            ck_v  <= 1'b1;                       // walk must end exactly at row_end (next cycle)
            ck_hw <= head_word;
            st    <= S_NEXT;
          end
        end else if (starve) begin
          err_decode <= 1'b1;
          walk <= 1'b0;
          st <= S_NEXT;
        end
      end
      S_NEXT: if (fq_infl == 5'd0 && rsp_data == '0) begin
        if (tok == 6'(n_tok - 7'd1)) begin
          tok <= 6'd0;
          row <= row + 25'd1;
          rel <= data_ring0 + r_qe2;               // word holding the next row's first bit
        end else begin
          tok <= tok + 6'd1;
        end
        rd_ph <= 3'd0;
        st    <= S_ROW;
      end
      S_FIN: begin
        rel       <= rb_q + wc_q;
        rows_done <= 1'b1;
        st        <= S_IDLE;
      end
      default: st <= S_IDLE;
    endcase

    if (ck_v && (ck_hw * 32'd576 + 32'(p) + (pop_q ? 32'd576 : 32'd0)) != row_end) err_decode <= 1'b1;

    // ---- directory: one word at a time, 18 entries written over 18 cycles ----
    if (req_ok && req_dir) dir_pend <= 1'b1;
    if (rsp_dir_v) begin
      dir_pend <= 1'b0;
      dir_word <= wd_q[575:0];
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
      logic [4:0] cnt_n;
      cnt_n = fq_cnt;
      if (step) p <= w_next;
      pop_q <= step && w_cross;
      if (kload) begin
        kk    <= pop_q ? kd1 : kd0;
        kk_ok <= 1'b1;
      end
      if (step) kk <= kk_nx;
      if (pop_q) begin
        for (int i = 0; i < FQ - 1; i++) fq[i] <= fq[i+1];
        cnt_n = cnt_n - 5'd1;
      end
      if (rsp_data_v) begin
        for (int j = 0; j < 4; j++)
          if (3'(j) < rsp_n1) fq[4'(cnt_n + 5'(j))] <= wd_q[576*j +: 576];
        cnt_n = cnt_n + 5'(rsp_n1);
      end
      if (!(st == S_ROW && rd_ph == 3'd6)) fq_cnt <= cnt_n;
    end
    if (req_ok && req_data) begin
      fq_next <= fq_next + 32'(req_span);
      dnext   <= dnext + 32'(req_span);
      left    <= left - 32'(req_span);
      left_z  <= (left[31:3] == 29'd0) && (left[2:0] <= 3'd4);   // this request takes the rest
    end
    walk_q <= walk;
    dtri   <= {fq[2], fq[1], fq[0]};
    dpop   <= pop_q;
    droom  <= (req_ok && req_data) ? $signed(avail - dnext - 32'd4) : $signed(avail - dnext);
    fq_infl <= fq_infl + ((req_ok && req_data) ? 5'(req_span) : 5'd0) - (rsp_data_v ? 5'(rsp_n1) : 5'd0);

    if (!rst_n) begin
      st         <= S_IDLE;
      walk       <= 1'b0;
      fq_cnt     <= 5'd0;
      fq_infl    <= 5'd0;
      pop_q      <= 1'b0;
      kk_ok      <= 1'b0;
      walk_q     <= 1'b0;
      left_z     <= 1'b1;
      dir_busy   <= 1'b0;
      dir_pend   <= 1'b0;
      err_decode <= 1'b0;
      err_count  <= 1'b0;
      rel        <= 32'd0;
      dv         <= 1'b0;
      dir_we     <= 1'b0;
      rows_done  <= 1'b0;
      ck_v       <= 1'b0;
    end
  end

  // ---- block decode (3 stages; WP-2.2b timing: the 1152 -> 524-bit shift by dp is split into
  // a 32-bit-granular select and a 0..31 shift) ----------------------------------------------------
  logic         c_v;
  logic [554:0] c_win;                          // dpair >> (32 * dp[9:5]), 524 + 31 bits
  logic [4:0]   c_lo;
  logic [15:0]  c_idx;
  logic [24:0]  c_row;
  logic [5:0]   c_tok;
  always_ff @(posedge clk) begin
    logic [1151:0] sh;
    logic [1151:0] dpair;
    dpair = dpop ? dtri[1727:576] : dtri[1151:0];
    sh = '0;
    for (int h = 0; h < 18; h++) if (dp[9:5] == 5'(h)) sh = dpair >> (32 * h);
    c_win <= sh[554:0];
    c_lo  <= dp[4:0];
    c_v   <= dv;
    c_idx <= didx;
    c_row <= drow;
    c_tok <= dtok;
    if (!rst_n) c_v <= 1'b0;
  end
  logic [523:0] blk;
  assign blk = 524'(c_win >> c_lo);
  logic         e_v;
  logic [523:0] e_blk;
  logic [15:0]  e_idx;
  logic [24:0]  e_row;
  logic [5:0]   e_tok;
  always_ff @(posedge clk) begin
    e_v   <= c_v;
    e_blk <= blk;
    e_idx <= c_idx;
    e_row <= c_row;
    e_tok <= c_tok;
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

  assign busy = (st != S_IDLE) || dv || c_v || e_v || blk_valid;
endmodule

`default_nettype wire
