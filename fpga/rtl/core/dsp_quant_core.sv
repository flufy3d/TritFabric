// TritFabric WP-2.2a - fixed-point DSP engine (one per DDR channel): Q4_K, Q6_K (+ lm_head),
// BF16_FOR32 (via for32_bf16_unpacker), BF16_RAW and F32.
//
// Integer K-quants: 128 elements (half a 256-block) x B_TILE = 4 tokens per cycle on a shared
// signed 7b x 8b MAC array with exact 16-element group sums (DSP / ALM mapped by Quartus):
//   Q4_K  I = sum_j sc_j * isum_j,  M = sum_j m_j * (bsums[2j] + bsums[2j+1])     (exact ints)
//         term_I = d * yd * I,  term_M = -dmin * yd * M       (2 terms / block, 1 / cycle)
//   Q6_K  S = sum_sb sc_sb * isum_sb  (q6 - 32 weights, 16-element sub-blocks)   (exact int)
//         term = d * yd * S                                   (1 term / block)
// Each term is an exact integer product sig(d) * sig(yd) * X placed into a 136-bit window
// anchored per token at Emax_t = max block exponent of yd (loader): exact unless a block's yd is
// 2^-32 below the token maximum (then truncated far below the result). One RNE per output.
// Q4_K rows stream 1 block / 2 cycles (72 B / cycle); Q6_K 3-row bundles (block i at byte 210i,
// up to 4 words, 105 B / cycle). B > 4: the row / bundle is replayed per 4-token tile.
//
// BF16 / F32 (token-serial, 36 lanes / cycle): exact products (8x8 or 24x24 significands),
// block-floating group sum aligned to the group's max exponent with 16 guard bits (truncation
// 2^-64 below the group max), then a 384-bit carry-save window anchored per token at the
// activation's max exponent (exact for every BF16 / F32 weight), one RNE per output. Rows are
// replayed per token from the ring.

`default_nettype none

module dsp_quant_core #(
  parameter int ACCQ_W = 136,
  parameter int ACCF_W = 384
) (
  input  wire logic          clk,
  input  wire logic          rst_n,
  // command (static while busy)
  input  wire logic          start,
  input  wire logic [2:0]    mode,         // 0 Q4_K, 1 Q6_K, 2 BF16_RAW, 3 BF16_FOR32, 4 F32
  input  wire logic [24:0]   rows,
  input  wire logic [15:0]   kb,           // Q4_K / Q6_K: blocks per row (K / 256)
  input  wire logic [15:0]   kw,           // BF16_RAW / F32: words per row; FOR32: blocks (K / 32)
  input  wire logic [6:0]    n_tok,
  input  wire logic [31:0]   ring_base,
  input  wire logic [31:0]   word_count,
  input  wire logic [8:0]    act_base,
  input  wire logic [8:0]    act_lpt,      // activation lines per token
  output logic               busy,
  output logic               done,
  output logic               err_decode,
  output logic               err_count,
  // ring
  input  wire logic [31:0]   avail,
  output logic               win_req,
  output logic [31:0]        win_base,
  input  wire logic          win_valid,
  input  wire logic [2303:0] win_data,
  output logic [31:0]        rel,
  // activation lines
  output logic               act_re,
  output logic [8:0]         act_addr,
  input  wire logic [1199:0] act_rdata [4],
  // per-token exponent anchors
  output logic [5:0]         em_tok [4],
  input  wire logic [7:0]    em_val [4],
  // results
  output logic               res_valid,
  output logic [5:0]         res_tok,
  output logic [24:0]        res_row,
  output logic [31:0]        res_val
);
  import tf_core_pkg::*;
  localparam logic [2:0] M_Q4K = 3'd0, M_Q6K = 3'd1, M_RAW = 3'd2, M_F32X = 3'd3, M_F32 = 3'd4;
  wire is_qk  = (mode == M_Q4K) || (mode == M_Q6K);
  logic [5:0] fe_tok;                  // token of the FP path stage that reads em_val[0]
  wire is_f32 = (mode == M_F32);
  wire is_for = (mode == M_F32X);

  // ======================================================================================
  // Sequencer (Q4_K / Q6_K / BF16_RAW / F32); FOR32 is driven by the unpacker
  // ======================================================================================
  logic        run;
  logic [24:0] r;            // row (Q4_K, RAW, F32) or bundle (Q6_K)
  logic [3:0]  tt;           // token tile (Q-K)
  logic [5:0]  t;            // token (FP)
  logic [3:0]  n_tiles;
  logic [15:0] blk;          // Q4_K block / Q6_K block index i (0 .. 3kb-1) / FP word
  logic        h;            // half
  logic [31:0] cbase;        // ring word of the current chunk
  logic [31:0] cwords;       // words of a chunk
  logic [15:0] q6_col;       // i / 3
  logic [1:0]  q6_slot;      // i % 3
  logic [15:0] q6_word;      // floor(210 i / 72)
  logic [6:0]  q6_off;       // 210 i % 72
  logic [24:0] n_chunks;

  // span / offset of the current issue
  logic [31:0] i_word;
  logic [2:0]  i_span;
  logic [3:0]  i_off6;
  always_comb begin
    i_off6 = 4'd0;
    case (mode)
      M_Q4K: begin i_word = cbase + 32'({blk, 1'b0}); i_span = 3'd2; end
      M_Q6K: begin
        i_word = cbase + 32'(q6_word);
        i_span = 3'(({1'b0, q6_off} + 8'd209) / 8'd72 + 8'd1);
        i_off6 = 4'(q6_off / 7'd6);
      end
      M_F32: begin i_word = cbase + 32'(blk); i_span = ((kw - blk) >= 16'd2) ? 3'd2 : 3'd1; end
      default: begin i_word = cbase + 32'(blk); i_span = 3'd1; end
    endcase
  end
  wire seq_mode  = (mode != M_F32X);
  wire can_issue = run && seq_mode && ($signed(avail - (i_word + 32'(i_span))) >= 0);

  // chunk geometry
  logic [15:0] q6_blocks;    // 3 kb
  logic [31:0] q6_bwords;    // ceil(630 kb / 72)
  always_comb begin
    q6_blocks = 16'(3 * kb);
    q6_bwords = (32'(kb) * 32'd630 + 32'd71) / 32'd72;
  end

  // end-of-unit conditions
  wire qk_unit_last = (mode == M_Q4K) ? (blk == kb - 16'd1 && h) : (blk == q6_blocks - 16'd1 && h);
  wire fp_unit_last = is_f32 ? (blk + 16'd2 >= kw) : (blk == kw - 16'd1);
  wire tile_last    = is_qk ? (tt == n_tiles - 4'd1) : (t == 6'(n_tok - 7'd1));
  wire unit_last    = is_qk ? qk_unit_last : fp_unit_last;

  logic [31:0] seq_rel;
  always_ff @(posedge clk) begin
    if (start) begin
      run      <= seq_mode;
      r        <= 25'd0;
      tt       <= 4'd0;
      t        <= 6'd0;
      n_tiles  <= 4'((n_tok + 7'd3) >> 2);
      blk      <= 16'd0;
      h        <= 1'b0;
      cbase    <= ring_base;
      seq_rel  <= ring_base;
      q6_col   <= 16'd0;
      q6_slot  <= 2'd0;
      q6_word  <= 16'd0;
      q6_off   <= 7'd0;
      case (mode)
        M_Q4K: begin cwords <= 32'({kb, 1'b0}); n_chunks <= rows; end
        M_Q6K: begin cwords <= q6_bwords; n_chunks <= (rows + 25'd2) / 25'd3; end
        default: begin cwords <= 32'(kw); n_chunks <= rows; end
      endcase
    end else if (can_issue) begin
      // advance within the unit
      if (is_qk) begin
        h <= ~h;
        if (h) begin
          blk <= blk + 16'd1;
          if (mode == M_Q6K) begin
            if (q6_slot == 2'd2) begin q6_slot <= 2'd0; q6_col <= q6_col + 16'd1; end
            else q6_slot <= q6_slot + 2'd1;
            // byte position += 210 = 2 words + 66 bytes (8-bit arithmetic: 66 + 66 > 127)
            if ({1'b0, q6_off} + 8'd66 >= 8'd72) begin
              q6_off  <= 7'({1'b0, q6_off} + 8'd66 - 8'd72);
              q6_word <= q6_word + 16'd3;
            end else begin
              q6_off  <= q6_off + 7'd66;
              q6_word <= q6_word + 16'd2;
            end
          end
        end
      end else begin
        blk <= blk + (is_f32 ? 16'd2 : 16'd1);
      end
      if (unit_last) begin
        blk <= 16'd0; h <= 1'b0;
        q6_col <= 16'd0; q6_slot <= 2'd0; q6_word <= 16'd0; q6_off <= 7'd0;
        if (tile_last) begin
          tt <= 4'd0;
          t  <= 6'd0;
          r  <= r + 25'd1;
          cbase   <= cbase + cwords;
          seq_rel <= cbase + cwords;
          if (r == n_chunks - 25'd1) run <= 1'b0;
        end else begin
          tt <= tt + 4'd1;
          t  <= t + 6'd1;
        end
      end
    end
    if (!rst_n) begin
      run     <= 1'b0;
      seq_rel <= 32'd0;
    end
  end

  // ======================================================================================
  // FOR32 unpacker
  // ======================================================================================
  logic         u_win_req;
  logic [31:0]  u_win_base, u_rel;
  logic         u_busy, u_done, u_errd, u_errc;
  logic         ub_v, ub_first, ub_last;
  logic [511:0] ub_bf;
  logic [15:0]  ub_idx;
  logic [24:0]  ub_row;
  logic [5:0]   ub_tok;
  for32_bf16_unpacker u_for32 (
    .clk(clk), .rst_n(rst_n), .start(start && is_for), .n_rows(rows), .blocks_per_row(kw), .n_tok(n_tok),
    .ring_base(ring_base), .word_count(word_count), .busy(u_busy), .err_decode(u_errd), .err_count(u_errc),
    .avail(avail), .win_req(u_win_req), .win_base(u_win_base), .win_valid(win_valid), .win_data(win_data),
    .rel(u_rel), .blk_valid(ub_v), .blk_bf16(ub_bf), .blk_idx(ub_idx), .blk_row(ub_row), .blk_tok(ub_tok),
    .blk_first(ub_first), .blk_last(ub_last), .rows_done(u_done)
  );
  assign err_decode = u_errd;
  assign err_count  = u_errc;

  assign win_req  = is_for ? u_win_req : can_issue;
  assign win_base = is_for ? u_win_base : i_word;
  assign rel      = is_for ? u_rel : seq_rel;

  // ======================================================================================
  // Issue metadata and activation reads
  // ======================================================================================
  typedef struct packed {
    logic        v;
    logic        h;
    logic [3:0]  off6;
    logic [1:0]  slot;
    logic        first;
    logic        last;
    logic [3:0]  tt;
    logic [5:0]  t;
    logic [24:0] row;
    logic [1:0]  nw;        // F32: words this cycle
  } meta_t;

  // FOR32 blocks: one cycle of delay so the activation read meets them
  logic         fb_v, fb_first, fb_last;
  logic [511:0] fb_bf;
  logic [15:0]  fb_idx;
  logic [24:0]  fb_row;
  logic [5:0]   fb_tok;
  always_ff @(posedge clk) begin
    fb_v     <= ub_v;
    fb_bf    <= ub_bf;
    fb_idx   <= ub_idx;
    fb_row   <= ub_row;
    fb_tok   <= ub_tok;
    fb_first <= ub_first;
    fb_last  <= ub_last;
    if (!rst_n) fb_v <= 1'b0;
  end

  meta_t m0;
  always_comb begin
    m0 = '0;
    if (is_for) begin
      m0.v     = ub_v;
      m0.h     = ub_idx[0];
      m0.first = ub_first;
      m0.last  = ub_last;
      m0.t     = ub_tok;
      m0.row   = ub_row;
    end else begin
      m0.v     = can_issue;
      m0.h     = (mode == M_RAW) ? blk[0] : h;
      m0.off6  = i_off6;
      m0.slot  = (mode == M_Q6K) ? q6_slot : 2'd0;
      m0.tt    = tt;
      m0.t     = t;
      m0.nw    = 2'(i_span);
      if (mode == M_Q4K) begin
        m0.first = (blk == 16'd0);      // the block terms are emitted on the h = 1 half
        m0.last  = qk_unit_last;
        m0.row   = r;
      end else if (mode == M_Q6K) begin
        m0.first = (q6_col == 16'd0);
        m0.last  = (q6_col == kb - 16'd1);
        m0.row   = r * 25'd3 + 25'(q6_slot);
      end else begin
        m0.first = (blk == 16'd0);
        m0.last  = fp_unit_last;
        m0.row   = r;
      end
    end
  end

  // activation line address: Q-K (all banks, tile tt): base + tt * lpt + 2*col + h
  //                           RAW: (t/4) * lpt + w/2;  F32: (t/4) * lpt + w/2;  FOR32: (t/4) * lpt + idx/2
  always_comb begin
    act_re = m0.v;
    case (mode)
      M_Q4K:  act_addr = act_base + 9'(tt) * act_lpt + 9'({blk[7:0], 1'b0}) + 9'(h);
      M_Q6K:  act_addr = act_base + 9'(tt) * act_lpt + 9'({q6_col[7:0], 1'b0}) + 9'(h);
      M_F32X: act_addr = act_base + 9'(ub_tok[5:2]) * act_lpt + 9'(ub_idx[15:1]);
      default: act_addr = act_base + 9'(t[5:2]) * act_lpt + 9'(blk[15:1]);
    endcase
  end

  meta_t m1, m2;
  logic [1199:0] a2 [4];
  always_ff @(posedge clk) begin
    m1 <= m0;
    m2 <= m1;
    for (int q = 0; q < 4; q++) a2[q] <= act_rdata[q];   // act data valid at c1 -> held to c2
    if (!rst_n) begin
      m1.v <= 1'b0;
      m2.v <= 1'b0;
    end
  end
  // FOR32 weights aligned with c2
  logic [511:0] fb2;
  always_ff @(posedge clk) fb2 <= fb_bf;

  // ======================================================================================
  // Q4_K / Q6_K integer path
  // ======================================================================================
  // c2: block extraction (Q6_K: 210 B at a 6-byte granular offset; Q4_K: 144 B at 0)
  logic [1679:0] blk_q;
  always_comb begin
    blk_q = win_data[1679:0];
    if (mode == M_Q6K)
      for (int o = 0; o < 12; o++) if (m2.off6 == 4'(o)) blk_q = win_data[48*o +: 1680];
  end
  meta_t         m3;
  logic [1679:0] blk3;
  logic [1199:0] a3 [4];
  always_ff @(posedge clk) begin
    m3   <= m2;
    blk3 <= blk_q;
    for (int q = 0; q < 4; q++) a3[q] <= a2[q];
    if (!rst_n) m3.v <= 1'b0;
  end

  // c3: weights of the half, scales
  logic signed [6:0] wq [128];
  logic [5:0]        q4sc [4], q4mn [4];
  logic signed [7:0] q6sc [8];
  logic [15:0]       dd, dmn;
  always_comb begin
    for (int e = 0; e < 128; e++) wq[e] = '0;
    for (int j = 0; j < 4; j++) begin q4sc[j] = '0; q4mn[j] = '0; end
    for (int k = 0; k < 8; k++) q6sc[k] = '0;
    dd  = '0;
    dmn = '0;
    if (mode == M_Q4K) begin
      dd  = blk3[15:0];
      dmn = blk3[31:16];
      for (int cc = 0; cc < 2; cc++)
        for (int hl = 0; hl < 2; hl++)
          for (int l = 0; l < 32; l++) begin
            logic [7:0] qb;
            qb = m3.h ? blk3[8*(16 + 64 + 32*cc + l) +: 8] : blk3[8*(16 + 32*cc + l) +: 8];
            wq[64*cc + 32*hl + l] = 7'(hl ? qb[7:4] : qb[3:0]);
          end
      for (int jj = 0; jj < 4; jj++) begin
        logic [11:0] sm;
        sm = q4k_scale_min(blk3[32 +: 96], (m3.h ? 4 : 0) + jj);
        q4sc[jj] = sm[5:0];
        q4mn[jj] = sm[11:6];
      end
    end else begin
      dd = blk3[8*208 +: 16];
      for (int l = 0; l < 32; l++) begin
        logic [7:0] ql0, ql1, qh;
        ql0 = m3.h ? blk3[8*(64 + l) +: 8]      : blk3[8*l +: 8];
        ql1 = m3.h ? blk3[8*(64 + 32 + l) +: 8] : blk3[8*(32 + l) +: 8];
        qh  = m3.h ? blk3[8*(128 + 32 + l) +: 8] : blk3[8*(128 + l) +: 8];
        wq[l]      = 7'($signed({1'b0, qh[1:0], ql0[3:0]}) - 7'sd32);
        wq[l + 32] = 7'($signed({1'b0, qh[3:2], ql1[3:0]}) - 7'sd32);
        wq[l + 64] = 7'($signed({1'b0, qh[5:4], ql0[7:4]}) - 7'sd32);
        wq[l + 96] = 7'($signed({1'b0, qh[7:6], ql1[7:4]}) - 7'sd32);
      end
      for (int k = 0; k < 8; k++) q6sc[k] = m3.h ? blk3[8*(192 + 8 + k) +: 8] : blk3[8*(192 + k) +: 8];
    end
  end
  meta_t             m4;
  logic signed [6:0] wq4 [128];
  logic [5:0]        q4sc4 [4], q4mn4 [4];
  logic signed [7:0] q6sc4 [8];
  logic [15:0]       dd4, dmn4;
  logic [1199:0]     a4 [4];
  always_ff @(posedge clk) begin
    m4    <= m3;
    wq4   <= wq;
    q4sc4 <= q4sc;
    q4mn4 <= q4mn;
    q6sc4 <= q6sc;
    dd4   <= dd;
    dmn4  <= dmn;
    for (int q = 0; q < 4; q++) a4[q] <= a3[q];
    if (!rst_n) m4.v <= 1'b0;
  end

  // c4: products + partial sums of 8 (group of 16 = 2 partials). The 7b x 8b products are kept in
  // ALMs (multstyle = "logic"): 512 tiny multipliers / channel would otherwise take ~600 DSP blocks.
  logic signed [17:0] pp5 [4][16];
  always_ff @(posedge clk) begin
    for (int q = 0; q < 4; q++)
      for (int k = 0; k < 16; k++) begin
        logic signed [17:0] s;
        s = '0;
        for (int l = 0; l < 8; l++)
          s = s + 18'(wq4[8*k + l]) * (* multstyle = "logic" *) 18'($signed(a4[q][8*(8*k + l) +: 8]));
        pp5[q][k] <= s;
      end
  end
  meta_t             m5;
  logic [5:0]        q4sc5 [4], q4mn5 [4];
  logic signed [7:0] q6sc5 [8];
  logic [15:0]       dd5, dmn5;
  logic [31:0]       yd5 [4];
  logic signed [15:0] bs5 [4][8];
  always_ff @(posedge clk) begin
    m5    <= m4;
    q4sc5 <= q4sc4;
    q4mn5 <= q4mn4;
    q6sc5 <= q6sc4;
    dd5   <= dd4;
    dmn5  <= dmn4;
    for (int q = 0; q < 4; q++) begin
      yd5[q] <= a4[q][Q8K_D_LSB +: 32];
      for (int k = 0; k < 8; k++) bs5[q][k] <= a4[q][Q8K_BS_LSB + 16*k +: 16];
    end
    if (!rst_n) m5.v <= 1'b0;
  end

  // c5: group sums, half integers
  logic signed [27:0] xa [4];     // Q4_K: I_h ; Q6_K: S_h
  logic signed [23:0] xm [4];     // Q4_K: M_h
  always_comb begin
    for (int q = 0; q < 4; q++) begin
      logic signed [18:0] g [8];
      for (int k = 0; k < 8; k++) g[k] = 19'(pp5[q][2*k]) + 19'(pp5[q][2*k+1]);
      xa[q] = '0;
      xm[q] = '0;
      if (mode == M_Q4K) begin
        for (int jj = 0; jj < 4; jj++) begin
          xa[q] = xa[q] + 28'($signed({1'b0, q4sc5[jj]})) * 28'(g[2*jj] + g[2*jj+1]);
          xm[q] = xm[q] + 24'($signed({1'b0, q4mn5[jj]})) * 24'(bs5[q][2*jj] + bs5[q][2*jj+1]);
        end
      end else begin
        for (int k = 0; k < 8; k++) xa[q] = xa[q] + 28'(q6sc5[k]) * 28'(g[k]);
      end
    end
  end
  meta_t              m6;
  logic signed [27:0] xa6 [4];
  logic signed [23:0] xm6 [4];
  logic [15:0]        dd6, dmn6;
  logic [31:0]        yd6 [4];
  always_ff @(posedge clk) begin
    m6   <= m5;
    xa6  <= xa;
    xm6  <= xm;
    dd6  <= dd5;
    dmn6 <= dmn5;
    yd6  <= yd5;
    if (!rst_n) m6.v <= 1'b0;
  end

  // c6: combine halves -> block terms (Q4_K: I then M on the next cycle; Q6_K: S)
  logic signed [28:0] hold_a [4];
  logic signed [24:0] hold_m [4];
  logic               tq_v;           // term valid
  logic               tq_isM;
  logic signed [28:0] tq_x [4];
  logic [15:0]        tq_d;
  logic [31:0]        tq_yd [4];
  logic               tq_first, tq_last;
  logic [1:0]         tq_slot;
  logic [3:0]         tq_tt;
  logic [24:0]        tq_row;
  // pending M term of Q4_K (issued the cycle after I)
  logic               pm_v;
  logic signed [28:0] pm_x [4];
  logic [15:0]        pm_d;
  logic [31:0]        pm_yd [4];
  logic               pm_last;
  logic [1:0]         pm_slot;
  logic [3:0]         pm_tt;
  logic [24:0]        pm_row;
  always_ff @(posedge clk) begin
    tq_v <= 1'b0;
    pm_v <= 1'b0;
    if (m6.v && is_qk && !m6.h) begin
      for (int q = 0; q < 4; q++) begin
        hold_a[q] <= 29'(xa6[q]);
        hold_m[q] <= 25'(xm6[q]);
      end
    end
    if (m6.v && is_qk && m6.h) begin
      tq_v     <= 1'b1;
      tq_isM   <= 1'b0;
      tq_d     <= dd6;
      tq_first <= m6.first;
      tq_last  <= (mode == M_Q6K) ? m6.last : 1'b0;
      tq_slot  <= m6.slot;
      tq_tt    <= m6.tt;
      tq_row   <= m6.row;
      for (int q = 0; q < 4; q++) begin
        tq_x[q]  <= hold_a[q] + 29'(xa6[q]);
        tq_yd[q] <= yd6[q];
      end
      if (mode == M_Q4K) begin
        pm_v    <= 1'b1;
        pm_d    <= dmn6;
        pm_last <= m6.last;
        pm_slot <= m6.slot;
        pm_tt   <= m6.tt;
        pm_row  <= m6.row;
        for (int q = 0; q < 4; q++) begin
          pm_x[q]  <= 29'(hold_m[q] + 25'(xm6[q]));
          pm_yd[q] <= yd6[q];
        end
      end
    end else if (pm_v) begin
      tq_v     <= 1'b1;
      tq_isM   <= 1'b1;
      tq_d     <= pm_d;
      tq_first <= 1'b0;
      tq_last  <= pm_last;
      tq_slot  <= pm_slot;
      tq_tt    <= pm_tt;
      tq_row   <= pm_row;
      tq_x     <= pm_x;
      tq_yd    <= pm_yd;
    end
    if (!rst_n) begin
      tq_v <= 1'b0;
      pm_v <= 1'b0;
    end
  end

  // term pipeline (4 token lanes): p1 = sig_d * sig_yd; p2 = p1 * X; shift; accumulate
  for (genvar q = 0; q < 4; q++) begin : g_tok
    assign em_tok[q] = is_qk ? 6'({tq_tt, 2'(q)}) : ((q == 0) ? fe_tok : 6'd0);
  end

  logic               k1_v, k1_first, k1_last, k1_neg [4];
  logic [1:0]         k1_slot;
  logic [3:0]         k1_tt;
  logic [24:0]        k1_row;
  logic [34:0]        k1_p1 [4];
  logic signed [28:0] k1_x [4];
  logic signed [9:0]  k1_sh [4];
  logic [7:0]         k1_em [4];
  always_ff @(posedge clk) begin
    k1_v     <= tq_v;
    k1_first <= tq_first;
    k1_last  <= tq_last;
    k1_slot  <= tq_slot;
    k1_tt    <= tq_tt;
    k1_row   <= tq_row;
    for (int q = 0; q < 4; q++) begin
      k1_p1[q]  <= 35'(f16_sig(tq_d)) * 35'(f32_sig(tq_yd[q]));
      k1_x[q]   <= tq_x[q];
      k1_neg[q] <= tq_d[15] ^ tq_yd[q][31] ^ tq_isM;
      // shift = (Ed' - 1) + (Ey' - Emax + 32)
      k1_sh[q]  <= 10'(f16_exp1(tq_d)) - 10'sd1 + 10'($signed({2'b00, f32_exp1(tq_yd[q])})) - 10'($signed({2'b00, em_val[q]})) + 10'sd32;
      k1_em[q]  <= em_val[q];
    end
    if (!rst_n) k1_v <= 1'b0;
  end
  logic               k2_v, k2_first, k2_last;
  logic [1:0]         k2_slot;
  logic [3:0]         k2_tt;
  logic [24:0]        k2_row;
  logic signed [63:0] k2_p2 [4];
  logic signed [9:0]  k2_sh [4];
  logic [7:0]         k2_em [4];
  always_ff @(posedge clk) begin
    k2_v     <= k1_v;
    k2_first <= k1_first;
    k2_last  <= k1_last;
    k2_slot  <= k1_slot;
    k2_tt    <= k1_tt;
    k2_row   <= k1_row;
    for (int q = 0; q < 4; q++) begin
      logic signed [63:0] pr;
      pr = 64'($signed({1'b0, k1_p1[q]})) * 64'(k1_x[q]);
      k2_p2[q] <= k1_neg[q] ? -pr : pr;
      k2_sh[q] <= k1_sh[q];
      k2_em[q] <= k1_em[q];
    end
    if (!rst_n) k2_v <= 1'b0;
  end
  logic                     k3_v, k3_first, k3_last;
  logic [1:0]               k3_slot;
  logic [3:0]               k3_tt;
  logic [24:0]              k3_row;
  logic signed [ACCQ_W-1:0] k3_t [4];
  logic [7:0]               k3_em [4];
  always_ff @(posedge clk) begin
    k3_v     <= k2_v;
    k3_first <= k2_first;
    k3_last  <= k2_last;
    k3_slot  <= k2_slot;
    k3_tt    <= k2_tt;
    k3_row   <= k2_row;
    for (int q = 0; q < 4; q++) begin
      logic signed [ACCQ_W-1:0] x;
      x = ACCQ_W'(k2_p2[q]);
      if (k2_sh[q] >= 0) k3_t[q] <= x <<< k2_sh[q];
      else if (k2_sh[q] > -10'sd64) k3_t[q] <= x >>> (-k2_sh[q]);
      else k3_t[q] <= '0;
      k3_em[q] <= k2_em[q];
    end
    if (!rst_n) k3_v <= 1'b0;
  end

  // accumulators [token lane][row slot]; completed rows -> per-lane done FIFOs
  logic signed [ACCQ_W-1:0] qacc [4][3];
  logic                     qd_push;
  logic signed [ACCQ_W-1:0] qd_val [4];
  logic [5:0]               qd_tok [4];
  logic [24:0]              qd_row;
  logic [7:0]               qd_em [4];
  always_ff @(posedge clk) begin
    qd_push <= 1'b0;
    if (k3_v) begin
      for (int q = 0; q < 4; q++) begin
        logic signed [ACCQ_W-1:0] nv;
        nv = k3_first ? k3_t[q] : qacc[q][k3_slot] + k3_t[q];
        qacc[q][k3_slot] <= nv;
        qd_val[q] <= nv;
        qd_tok[q] <= 6'({k3_tt, 2'(q)});
        qd_em[q]  <= k3_em[q];
      end
      qd_row  <= k3_row;
      qd_push <= k3_last;
    end
    if (!rst_n) qd_push <= 1'b0;
  end

  // 4 lane FIFOs (depth 4) -> one converter, round robin
  localparam int QE_W = ACCQ_W + 6 + 25 + 8;
  logic [QE_W-1:0] qf_dout [4];
  logic            qf_empty [4];
  logic            qf_pop [4];
  for (genvar q = 0; q < 4; q++) begin : g_qf
    tf_fifo_reg #(.W(QE_W), .D(4)) u_qf (
      .clk(clk), .rst_n(rst_n), .push(qd_push), .din({qd_val[q], qd_tok[q], qd_row, qd_em[q]}),
      .pop(qf_pop[q]), .dout(qf_dout[q]), .empty(qf_empty[q]), .full(), .count()
    );
  end
  logic [1:0] qrr;
  logic       qsel_v;
  logic [1:0] qsel;
  always_comb begin
    qsel_v = 1'b0;
    qsel   = qrr;
    for (int k = 3; k >= 0; k--) begin
      logic [1:0] c;
      c = qrr + 2'(k);
      if (!qf_empty[c]) begin
        qsel_v = 1'b1;
        qsel   = c;
      end
    end
    for (int q = 0; q < 4; q++) qf_pop[q] = qsel_v && (qsel == 2'(q));
  end
  always_ff @(posedge clk) begin
    if (qsel_v) qrr <= qsel + 2'd1;
    if (!rst_n) qrr <= 2'd0;
  end

  // ======================================================================================
  // BF16 / F32 path (token-serial)
  // ======================================================================================
  // c2 lanes: weights, activations
  logic [15:0] fwb [36], fxb [36];
  logic [31:0] fwf [36], fxf [36];
  logic [35:0] flane_ok;
  logic [1199:0] fa;
  always_comb begin
    fa = a2[m2.t[1:0]];
    for (int i = 0; i < 36; i++) begin
      fwb[i] = '0; fxb[i] = '0; fwf[i] = '0; fxf[i] = '0;
      flane_ok[i] = 1'b0;
      case (mode)
        M_RAW: begin
          fwb[i] = win_data[16*i +: 16];
          fxb[i] = m2.h ? fa[576 + 16*i +: 16] : fa[16*i +: 16];
          flane_ok[i] = 1'b1;
        end
        M_F32X: if (i < 32) begin
          fwb[i] = fb2[16*i +: 16];
          fxb[i] = m2.h ? fa[512 + 16*i +: 16] : fa[16*i +: 16];
          flane_ok[i] = 1'b1;
        end
        M_F32: begin
          fwf[i] = win_data[32*i +: 32];
          fxf[i] = fa[32*i +: 32];
          flane_ok[i] = (i < 18) || (m2.nw == 2'd2);
        end
        default: ;
      endcase
    end
  end
  // f1: products
  logic        f1_v, f1_first, f1_last;
  logic [5:0]  f1_t;
  logic [24:0] f1_row;
  logic [47:0] f1_p [36];
  logic [8:0]  f1_e [36];
  logic        f1_s [36];
  always_ff @(posedge clk) begin
    f1_v     <= m2.v && !is_qk;
    f1_first <= m2.first;
    f1_last  <= m2.last;
    f1_t     <= m2.t;
    f1_row   <= m2.row;
    for (int i = 0; i < 36; i++) begin
      if (is_f32) begin
        f1_p[i] <= flane_ok[i] ? 48'(f32_sig(fwf[i])) * 48'(f32_sig(fxf[i])) : 48'd0;
        f1_e[i] <= 9'(f32_exp1(fwf[i])) + 9'(f32_exp1(fxf[i]));
        f1_s[i] <= fwf[i][31] ^ fxf[i][31];
      end else begin
        f1_p[i] <= flane_ok[i] ? {16'(bf16_sig(fwb[i])) * (* multstyle = "logic" *) 16'(bf16_sig(fxb[i])), 32'd0} : 48'd0;
        f1_e[i] <= 9'(bf16_exp1(fwb[i])) + 9'(bf16_exp1(fxb[i]));
        f1_s[i] <= fwb[i][15] ^ fxb[i][15];
      end
    end
    if (!rst_n) f1_v <= 1'b0;
  end
  // f2: group max exponent (non-zero products only)
  logic [8:0] emax_g;
  always_comb begin
    emax_g = 9'd0;
    for (int i = 0; i < 36; i++) if (f1_p[i] != 48'd0 && f1_e[i] > emax_g) emax_g = f1_e[i];
  end
  logic        f2_v, f2_first, f2_last;
  logic [5:0]  f2_t;
  logic [24:0] f2_row;
  logic [47:0] f2_p [36];
  logic [8:0]  f2_d [36];
  logic        f2_s [36];
  logic [8:0]  f2_eg;
  always_ff @(posedge clk) begin
    f2_v     <= f1_v;
    f2_first <= f1_first;
    f2_last  <= f1_last;
    f2_t     <= f1_t;
    f2_row   <= f1_row;
    f2_eg    <= emax_g;
    for (int i = 0; i < 36; i++) begin
      f2_p[i] <= f1_p[i];
      f2_d[i] <= emax_g - f1_e[i];
      f2_s[i] <= f1_s[i];
    end
    if (!rst_n) f2_v <= 1'b0;
  end
  // f3: align to the group exponent with 16 guard bits (signed)
  logic signed [64:0] f3_a [36];
  logic        f3_v, f3_first, f3_last;
  logic [5:0]  f3_t;
  logic [24:0] f3_row;
  logic [8:0]  f3_eg;
  always_ff @(posedge clk) begin
    for (int i = 0; i < 36; i++) begin
      logic [63:0] al;
      al = (f2_d[i] >= 9'd64) ? 64'd0 : ({f2_p[i], 16'd0} >> f2_d[i]);
      f3_a[i] <= f2_s[i] ? -$signed({1'b0, al}) : $signed({1'b0, al});
    end
    f3_v     <= f2_v;
    f3_first <= f2_first;
    f3_last  <= f2_last;
    f3_t     <= f2_t;
    f3_row   <= f2_row;
    f3_eg    <= f2_eg;
    if (!rst_n) f3_v <= 1'b0;
  end
  // f4: group sum (36 -> 6 partial sums), f5: final sum
  logic signed [67:0] f4_ps [6];
  logic        f4_v, f4_first, f4_last;
  logic [5:0]  f4_t;
  logic [24:0] f4_row;
  logic [8:0]  f4_eg;
  always_ff @(posedge clk) begin
    for (int k = 0; k < 6; k++) begin
      logic signed [67:0] s;
      s = '0;
      for (int l = 0; l < 6; l++) s = s + 68'(f3_a[6*k + l]);
      f4_ps[k] <= s;
    end
    f4_v     <= f3_v;
    f4_first <= f3_first;
    f4_last  <= f3_last;
    f4_t     <= f3_t;
    f4_row   <= f3_row;
    f4_eg    <= f3_eg;
    if (!rst_n) f4_v <= 1'b0;
  end
  logic signed [70:0] f5_v_sum;
  logic        f5_v, f5_first, f5_last;
  logic [5:0]  f5_t;
  logic [24:0] f5_row;
  logic [8:0]  f5_eg;
  always_ff @(posedge clk) begin
    f5_v_sum <= 71'(f4_ps[0]) + 71'(f4_ps[1]) + 71'(f4_ps[2]) + 71'(f4_ps[3]) + 71'(f4_ps[4]) + 71'(f4_ps[5]);
    f5_v     <= f4_v;
    f5_first <= f4_first;
    f5_last  <= f4_last;
    f5_t     <= f4_t;
    f5_row   <= f4_row;
    f5_eg    <= f4_eg;
    if (!rst_n) f5_v <= 1'b0;
  end
  // f6: place into the token window: sh = Eg - Emax_x(t) + 51
  assign fe_tok = f5_t;
  logic signed [ACCF_W-1:0] f6_t;
  logic        f6_v, f6_first, f6_last;
  logic [5:0]  f6_tok;
  logic [24:0] f6_row;
  logic [7:0]  f6_em;
  always_ff @(posedge clk) begin
    logic signed [10:0] sh;
    logic signed [ACCF_W-1:0] x;
    sh = 11'($signed({2'b00, f5_eg})) - 11'($signed({3'b000, em_val[0]})) + 11'sd51;
    x  = ACCF_W'(f5_v_sum);
    if (sh >= 0) f6_t <= x <<< sh;
    else if (sh > -11'sd72) f6_t <= x >>> (-sh);
    else f6_t <= '0;
    f6_v     <= f5_v;
    f6_first <= f5_first;
    f6_last  <= f5_last;
    f6_tok   <= f5_t;
    f6_row   <= f5_row;
    f6_em    <= em_val[0];
    if (!rst_n) f6_v <= 1'b0;
  end
  // f7: carry-save accumulation; completed rows -> resolver
  logic [ACCF_W-1:0] cs_s, cs_c;
  logic              rv0;
  logic [ACCF_W-1:0] rs0, rc0;
  logic [5:0]        rtok0;
  logic [24:0]       rrow0;
  logic [7:0]        rem0;
  always_ff @(posedge clk) begin
    rv0 <= 1'b0;
    if (f6_v) begin
      logic [ACCF_W-1:0] s_in, c_in, ns, nc;
      s_in = f6_first ? '0 : cs_s;
      c_in = f6_first ? '0 : cs_c;
      ns = s_in ^ c_in ^ f6_t;
      nc = ((s_in & c_in) | (s_in & f6_t) | (c_in & f6_t)) << 1;
      cs_s <= ns;
      cs_c <= nc;
      if (f6_last) begin
        rv0   <= 1'b1;
        rs0   <= ns;
        rc0   <= nc;
        rtok0 <= f6_tok;
        rrow0 <= f6_row;
        rem0  <= f6_em;
      end
    end
    if (!rst_n) rv0 <= 1'b0;
  end
  // resolver: 384-bit add in 4 x 96-bit carry-pipelined stages, then |.|
  localparam int SEG = ACCF_W / 4;
  logic [ACCF_W-1:0] rsum [1:4];
  logic [ACCF_W-1:0] rs [1:4], rc [1:4];
  logic              rcy [1:4];
  logic              rv [1:4];
  logic [5:0]        rtok [1:4];
  logic [24:0]       rrow [1:4];
  logic [7:0]        rem [1:4];
  for (genvar k = 0; k < 4; k++) begin : g_res
    // stage k adds segment k (carry from stage k-1)
    logic [ACCF_W-1:0] i_s, i_c, i_sum;
    logic              i_cy, i_v;
    logic [5:0]        i_tok;
    logic [24:0]       i_row;
    logic [7:0]        i_em;
    if (k == 0) begin : g_in0
      assign i_s = rs0; assign i_c = rc0; assign i_sum = '0; assign i_cy = 1'b0;
      assign i_v = rv0; assign i_tok = rtok0; assign i_row = rrow0; assign i_em = rem0;
    end else begin : g_ink
      assign i_s = rs[k]; assign i_c = rc[k]; assign i_sum = rsum[k]; assign i_cy = rcy[k];
      assign i_v = rv[k]; assign i_tok = rtok[k]; assign i_row = rrow[k]; assign i_em = rem[k];
    end
    always_ff @(posedge clk) begin
      logic [SEG:0] part;
      part = {1'b0, i_s[SEG*k +: SEG]} + {1'b0, i_c[SEG*k +: SEG]} + {{SEG{1'b0}}, i_cy};
      rsum[k+1] <= i_sum;
      rsum[k+1][SEG*k +: SEG] <= part[SEG-1:0];
      rcy[k+1]  <= part[SEG];
      rs[k+1]   <= i_s;
      rc[k+1]   <= i_c;
      rv[k+1]   <= i_v;
      rtok[k+1] <= i_tok;
      rrow[k+1] <= i_row;
      rem[k+1]  <= i_em;
      if (!rst_n) rv[k+1] <= 1'b0;
    end
  end
  logic              fz_v;
  logic [ACCF_W-1:0] fz_mag;
  logic              fz_sgn;
  logic [5:0]        fz_tok;
  logic [24:0]       fz_row;
  logic [7:0]        fz_em;
  always_ff @(posedge clk) begin
    fz_v   <= rv[4];
    fz_sgn <= rsum[4][ACCF_W-1];
    fz_mag <= rsum[4][ACCF_W-1] ? ACCF_W'(-rsum[4]) : rsum[4];
    fz_tok <= rtok[4];
    fz_row <= rrow[4];
    fz_em  <= rem[4];
    if (!rst_n) fz_v <= 1'b0;
  end

  // ======================================================================================
  // conversion to FP32 (Q-K: W = 136, f0 = Emax - 206; FP: W = 384, f0 = Emax - 367)
  // ======================================================================================
  logic                 cq_v, cq_sgn;
  logic [ACCQ_W-1:0]    cq_mag;
  logic [5:0]           cq_tok;
  logic [24:0]          cq_row;
  logic signed [13:0]   cq_f0;
  always_ff @(posedge clk) begin
    logic signed [ACCQ_W-1:0] a;
    logic [7:0] em;
    a  = qf_dout[qsel][QE_W-1 -: ACCQ_W];
    em = qf_dout[qsel][7:0];
    cq_v   <= qsel_v;
    cq_sgn <= a[ACCQ_W-1];
    cq_mag <= a[ACCQ_W-1] ? ACCQ_W'(-a) : a;
    cq_tok <= qf_dout[qsel][8 + 25 +: 6];
    cq_row <= qf_dout[qsel][8 +: 25];
    cq_f0  <= 14'($signed({6'd0, em})) - 14'sd206;
    if (!rst_n) cq_v <= 1'b0;
  end
  logic        cq_ov;
  logic [31:0] cq_res;
  tf_fx_round_f32 #(.W(ACCQ_W), .EW(14)) u_cvq (
    .clk(clk), .rst_n(rst_n), .in_valid(cq_v), .mag(cq_mag), .sign(cq_sgn), .f0(cq_f0), .sticky_in(1'b0),
    .force_en(1'b0), .force_val(32'd0), .out_valid(cq_ov), .res(cq_res)
  );
  logic        cf_ov;
  logic [31:0] cf_res;
  tf_fx_round_f32 #(.W(ACCF_W), .EW(14)) u_cvf (
    .clk(clk), .rst_n(rst_n), .in_valid(fz_v), .mag(fz_mag), .sign(fz_sgn),
    .f0(14'($signed({6'd0, fz_em})) - 14'sd367), .sticky_in(1'b0),
    .force_en(1'b0), .force_val(32'd0), .out_valid(cf_ov), .res(cf_res)
  );
  logic [5:0]  ctq [2], ctf [2];
  logic [24:0] crq [2], crf [2];
  always_ff @(posedge clk) begin
    ctq[0] <= cq_tok; ctq[1] <= ctq[0];
    crq[0] <= cq_row; crq[1] <= crq[0];
    ctf[0] <= fz_tok; ctf[1] <= ctf[0];
    crf[0] <= fz_row; crf[1] <= crf[0];
  end
  always_comb begin
    res_valid = cq_ov | cf_ov;
    res_val   = cq_ov ? cq_res : cf_res;
    res_tok   = cq_ov ? ctq[1] : ctf[1];
    res_row   = cq_ov ? crq[1] : crf[1];
  end

  // ======================================================================================
  // busy / done
  // ======================================================================================
  logic [31:0] hist;
  logic        any_v;
  always_comb begin
    any_v = run | u_busy | m1.v | m2.v | m3.v | m4.v | m5.v | m6.v | tq_v | pm_v | k1_v | k2_v | k3_v | qd_push |
            qsel_v | cq_v | cq_ov | fb_v | f1_v | f2_v | f3_v | f4_v | f5_v | f6_v | rv0 | fz_v | cf_ov;
    for (int k = 1; k <= 4; k++) any_v = any_v | rv[k];
  end
  always_ff @(posedge clk) begin
    hist <= {hist[30:0], any_v};
    done <= 1'b0;
    if (start) busy <= 1'b1;
    else if (busy && !any_v && hist == 32'd0) begin
      busy <= 1'b0;
      done <= 1'b1;
    end
    if (!rst_n) begin
      hist <= '0;
      busy <= 1'b0;
      done <= 1'b0;
    end
  end
endmodule

`default_nettype wire
