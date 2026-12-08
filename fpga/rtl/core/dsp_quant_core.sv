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
  input  wire logic [24:0]   rows3,        // ceil(rows / 3) (Q6_K bundles; computed by the core)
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
  // per-token exponent anchors: em_tok is presented one stage ahead of its use and the core
  // registers the lookup (em_val is valid the cycle after em_tok; WP-2.2b timing)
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
  logic [5:0] fe_tok;                  // token of the FP path stage ahead of the one that reads em_val[0]
  wire is_f32 = (mode == M_F32);
  wire is_for = (mode == M_F32X);

  // ======================================================================================
  // Sequencer (Q4_K / Q6_K / BF16_RAW / F32); FOR32 is driven by the unpacker
  // ======================================================================================
  logic        run;
  logic [24:0] r;            // row (Q4_K, RAW, F32) or bundle (Q6_K)
  logic [3:0]  tt;           // token tile (Q-K)
  logic [5:0]  t;            // token (FP)
  logic [15:0] blk;          // Q4_K block / Q6_K block index i (0 .. 3kb-1) / FP word
  logic        h;            // half
  logic [31:0] cbase;        // ring word of the current chunk
  logic [31:0] cwords;       // words of a chunk
  logic [15:0] q6_col;       // i / 3
  logic [1:0]  q6_slot;      // i % 3
  logic [15:0] q6_word;      // floor(210 i / 72)
  logic [6:0]  q6_off;       // 210 i % 72
  logic [24:0] last_r;       // chunks - 1 (rows, or Q6_K bundles)

  // span / offset of the current issue
  logic [31:0] i_word;
  logic [2:0]  i_span;
  logic [3:0]  i_off6;
  logic [16:0] i_ofs;          // word offset of the issue inside the chunk
  always_comb begin
    i_off6 = 4'd0;
    case (mode)
      M_Q4K: begin i_ofs = {blk, 1'b0}; i_span = 3'd2; end
      M_Q6K: begin
        i_ofs = 17'(q6_word);
        // words touched by 210 bytes at byte offset q6_off (a multiple of 6, 0..66):
        // floor((q6_off + 209) / 72) + 1 = 3 for q6_off <= 6, else 4
        i_span = (q6_off >= 7'd7) ? 3'd4 : 3'd3;
        for (int o = 0; o < 12; o++) if (q6_off == 7'(6 * o)) i_off6 = 4'(o);
      end
      M_F32: begin i_ofs = 17'(blk); i_span = ((kw - blk) >= 16'd2) ? 3'd2 : 3'd1; end
      default: begin i_ofs = 17'(blk); i_span = 3'd1; end
    endcase
    i_word = cbase + 32'(i_ofs);
  end
  wire seq_mode  = (mode != M_F32X);
  // Issue test (WP-2.2b timing): room = avail - cbase is registered (kept consistent with cbase;
  // avail one cycle stale = conservative), so the test is a short compare against the offset
  // inside the chunk: avail - (cbase + ofs + span) >= 0  <=>  room >= 0 and room >= ofs + span.
  // ofs + span of the current issue is kept in a register too (need_q, = i_need; it is set from
  // the state the sequencer moves to), so the issue loop is one compare of two registers.
  logic signed [31:0] room;
  logic [31:0]        cnext;      // cbase + cwords (ring word of the next chunk)
  wire  [17:0]        i_need = 18'(i_ofs) + 18'(i_span);
  logic [17:0]        need_q;
  wire can_issue = run && seq_mode && !room[31] && (room[30:0] >= 31'(need_q));

  // chunk geometry
  logic [15:0] q6_blocks;    // 3 kb
  logic [31:0] q6_bwords;    // ceil(630 kb / 72)
  always_comb q6_blocks = 16'(3 * kb);
  // registered (WP-2.2b timing): kb is quasi-static and stable at least 2 cycles before start
  always_ff @(posedge clk) q6_bwords <= (32'(kb) * 32'd35 + 32'd3) >> 2;   // = (630 kb + 71) / 72 exactly

  // end-of-unit conditions; the limits are registered (WP-2.2b timing). kb / kw / mode are
  // quasi-static; n_tok may change together with start (Top-K tiles), and the limits are only
  // read from the cycle after start on (first issue), when they already hold the new values.
  logic [15:0] lim_qk;          // last block of a Q-K unit: kb - 1 (Q4_K) or 3 kb - 1 (Q6_K)
  logic [15:0] lim_w1;          // kw - 1
  logic [15:0] lim_w2;          // kw - 2
  logic        kw_le2;          // kw <= 2
  logic [5:0]  lim_t;           // n_tok - 1
  logic [3:0]  lim_tt;          // token tiles - 1
  always_ff @(posedge clk) begin
    lim_qk <= (mode == M_Q4K) ? kb - 16'd1 : q6_blocks - 16'd1;
    lim_w1 <= kw - 16'd1;
    lim_w2 <= kw - 16'd2;
    kw_le2 <= (kw <= 16'd2);
    lim_t  <= 6'(n_tok - 7'd1);
    lim_tt <= 4'((n_tok + 7'd3) >> 2) - 4'd1;
  end
  wire qk_unit_last = (blk == lim_qk) && h;
  wire fp_unit_last = is_f32 ? (kw_le2 || blk >= lim_w2) : (blk == lim_w1);
  wire tile_last    = is_qk ? (tt == lim_tt) : (t == lim_t);
  wire unit_last    = is_qk ? qk_unit_last : fp_unit_last;

  // need of the first issue of a unit (blk = 0, h = 0, Q6_K byte offset 0) and of the issue after
  // the current one inside the same unit (the next state below, same formulas as i_ofs / i_span,
  // each written as one add of a small increment):
  //   Q4_K  2 blk' + 2              = 2 blk + (h ? 4 : 2)
  //   Q6_K  q6_word' + span(q6_off') = q6_word + (h ? word step + span(q6_off + 66 mod 72) : span(q6_off))
  //   F32   blk' + span(blk')       = blk + ((kw - blk >= 4) ? 4 : 3)   (blk' = blk + 2 < kw here)
  //   RAW   blk' + 1                = blk + 2
  logic [17:0] need0, need_adv;
  always_comb begin
    logic [7:0] o66;
    logic [6:0] q6o_n;
    logic [2:0] q6_inc;
    case (mode)
      M_Q4K:   need0 = 18'd2;
      M_Q6K:   need0 = 18'd3;
      M_F32:   need0 = (kw >= 16'd2) ? 18'd2 : 18'd1;
      default: need0 = 18'd1;
    endcase
    o66    = {1'b0, q6_off} + 8'd66;
    q6o_n  = (o66 >= 8'd72) ? 7'(o66 - 8'd72) : 7'(o66);
    q6_inc = !h ? ((q6_off >= 7'd7) ? 3'd4 : 3'd3)
                : (((o66 >= 8'd72) ? 3'd3 : 3'd2) + ((q6o_n >= 7'd7) ? 3'd4 : 3'd3));
    case (mode)
      M_Q4K:   need_adv = 18'({blk, 1'b0}) + (h ? 18'd4 : 18'd2);
      M_Q6K:   need_adv = 18'(q6_word) + 18'(q6_inc);
      M_F32:   need_adv = 18'(blk) + (((kw - blk) >= 16'd4) ? 18'd4 : 18'd3);
      default: need_adv = 18'(blk) + 18'd2;
    endcase
  end

  logic [31:0] seq_rel;
  always_ff @(posedge clk) begin
    if (start) begin
      run      <= seq_mode;
      r        <= 25'd0;
      tt       <= 4'd0;
      t        <= 6'd0;
      blk      <= 16'd0;
      h        <= 1'b0;
      cbase    <= ring_base;
      seq_rel  <= ring_base;
      room     <= $signed(avail - ring_base);
      q6_col   <= 16'd0;
      q6_slot  <= 2'd0;
      q6_word  <= 16'd0;
      q6_off   <= 7'd0;
      need_q   <= need0;
      case (mode)
        M_Q4K: begin cwords <= 32'({kb, 1'b0}); cnext <= ring_base + 32'({kb, 1'b0}); last_r <= rows - 25'd1; end
        M_Q6K: begin cwords <= q6_bwords; cnext <= ring_base + q6_bwords; last_r <= rows3 - 25'd1; end
        default: begin cwords <= 32'(kw); cnext <= ring_base + 32'(kw); last_r <= rows - 25'd1; end
      endcase
    end else if (can_issue) begin
      need_q <= unit_last ? need0 : need_adv;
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
          cbase   <= cnext;
          seq_rel <= cnext;
          cnext   <= cnext + cwords;
          if (r == last_r) run <= 1'b0;
        end else begin
          tt <= tt + 4'd1;
          t  <= t + 6'd1;
        end
      end
    end
    // room follows cbase: three parallel differences, selected by the registers' next-state case
    if (!start) room <= (can_issue && unit_last && tile_last) ? $signed(avail - cnext) : $signed(avail - cbase);
    if (!rst_n) begin
      run     <= 1'b0;
      seq_rel <= 32'd0;
    end
  end
`ifndef SYNTHESIS
  always_ff @(posedge clk) if (rst_n && run && !start && need_q != i_need)
    $error("%m: need_q %0d != i_need %0d (mode %0d blk %0d h %0d)", need_q, i_need, mode, blk, h);
`endif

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
      // (4-bit x 9-bit products kept in ALMs: a DSP would absorb tt / t as its input registers,
      // whose ~1.2 ns setup time is paid by the whole sequencer loop; WP-2.2b timing)
      M_Q4K:  act_addr = act_base + 9'(tt) * (* multstyle = "logic" *) act_lpt + 9'({blk[7:0], 1'b0}) + 9'(h);
      M_Q6K:  act_addr = act_base + 9'(tt) * (* multstyle = "logic" *) act_lpt + 9'({q6_col[7:0], 1'b0}) + 9'(h);
      M_F32X: act_addr = act_base + 9'(ub_tok[5:2]) * (* multstyle = "logic" *) act_lpt + 9'(ub_idx[15:1]);
      default: act_addr = act_base + 9'(t[5:2]) * (* multstyle = "logic" *) act_lpt + 9'(blk[15:1]);
    endcase
  end

  // issue (c0) -> window data at c0 + WIN_LAT (called c2 below; hop registers of tf_matrix_core,
  // see tf_core_pkg); the activation lines arrive one cycle earlier and are held to c2
  meta_t m2;
  meta_t mp [WIN_LAT];
  logic  mp_any;
  logic [1199:0] a2 [4];
  logic [1199:0] fa2;            // FP path: the token's activation line, selected one stage early
  always_ff @(posedge clk) begin
    mp[0] <= m0;
    for (int k = 1; k < WIN_LAT; k++) mp[k] <= mp[k-1];
    for (int q = 0; q < 4; q++) a2[q] <= act_rdata[q];
    fa2 <= act_rdata[mp[WIN_LAT-2].t[1:0]];
    if (!rst_n) for (int k = 0; k < WIN_LAT; k++) mp[k].v <= 1'b0;
  end
  assign m2 = mp[WIN_LAT-1];
  always_comb begin
    mp_any = 1'b0;
    for (int k = 0; k < WIN_LAT; k++) mp_any |= mp[k].v;
  end
  // FOR32 weights aligned with c2 (fb_bf is the block one cycle after its issue)
  logic [511:0] fb2;
  tf_pipe #(.W(512), .N(WIN_LAT - 1)) u_fb2 (.clk(clk), .d(fb_bf), .q(fb2));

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
  // c4: the DSP operands in ALM registers (WP-2.2b P2): the weights wq4 (decoded in c3 from blk3,
  // m3.h and mode) and the activation lines a4. Without this stage the c3 decode ended in the DSP
  // input registers: mode / blk3 -> 2 logic levels -> a DSP column far away (P1: 44 failing
  // endpoints); now every DSP operand comes from a flip-flop with no logic in between.
  meta_t             m4;
  logic signed [6:0] wq4 [128];
  logic [5:0]        q4sc4 [4], q4mn4 [4];
  logic signed [7:0] q6sc4 [8];
  logic [15:0]       dd4, dmn4;
  logic [1199:0]     a4 [4];                 // (bits < 1024: DSP operands; d and the bsums above)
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

  // c4i / c4a: the 7b x 8b products in DSP blocks (WP-2.2b P1; were 512 ALM multipliers per
  // channel): one Arria 10 DSP block per element pair and token computes
  // w[2i] * y[2i] + w[2i+1] * y[2i+1] (m18x18_sumof2, tf_dsp_sumof2, 4 x 64 = 256 blocks per
  // channel). Its input registers are the c4i stage (operands wq4 / a4 of c4), its output
  // register is c4a. Then c4b / c5p group sums of 16 -> c5a Q4_K group pairs -> c5b scale
  // products -> c5c half integers.
  logic signed [15:0] pr4 [4][64];           // pair sums, |.| <= 2 * 32 * 128
  for (genvar q = 0; q < 4; q++) begin : g_kq
    for (genvar e = 0; e < 64; e++) begin : g_kp
      tf_dsp_sumof2 #(.XW(7), .YW(8), .RW(16)) u_mac (
        .clk(clk),
        .ax(wq4[2*e]),     .ay(a4[q][16*e +: 8]),
        .bx(wq4[2*e + 1]), .by(a4[q][16*e + 8 +: 8]),
        .r(pr4[q][e])
      );
    end
  end
  // metadata of c4i (the cycle the operands sit in the DSP input registers)
  meta_t              m4i;
  logic [5:0]         q4sc4i [4], q4mn4i [4];
  logic signed [7:0]  q6sc4i [8];
  logic [15:0]        dd4i, dmn4i;
  logic [31:0]        yd4i [4];
  logic signed [15:0] bs4i [4][8];
  always_ff @(posedge clk) begin
    for (int q = 0; q < 4; q++) begin
      yd4i[q] <= a4[q][Q8K_D_LSB +: 32];
      for (int k = 0; k < 8; k++) bs4i[q][k] <= a4[q][Q8K_BS_LSB + 16*k +: 16];
    end
    m4i    <= m4;
    q4sc4i <= q4sc4;
    q4mn4i <= q4mn4;
    q6sc4i <= q6sc4;
    dd4i   <= dd4;
    dmn4i  <= dmn4;
    if (!rst_n) m4i.v <= 1'b0;
  end
  meta_t              m4a;
  logic [5:0]         q4sc4a [4], q4mn4a [4];
  logic signed [7:0]  q6sc4a [8];
  logic [15:0]        dd4a, dmn4a;
  logic [31:0]        yd4a [4];
  logic signed [15:0] bs4a [4][8];
  always_ff @(posedge clk) begin
    yd4a   <= yd4i;
    bs4a   <= bs4i;
    m4a    <= m4i;
    q4sc4a <= q4sc4i;
    q4mn4a <= q4mn4i;
    q6sc4a <= q6sc4i;
    dd4a   <= dd4i;
    dmn4a  <= dmn4i;
    if (!rst_n) m4a.v <= 1'b0;
  end
  // c4b: one level of 3-input adders on the DSP pair sums (3 partial sums per group of 16 products:
  // 3 + 3 + 2 pair sums), registered, so the DSP output registers (in the DSP columns) feed one
  // adder level only; c5p: group sums (one more 3-input adder level); c5a: Q4_K pair sums of groups
  // / bsums (one adder level)
  logic signed [17:0] pp5 [4][8][3];
  meta_t             m5;
  logic [5:0]        q4sc5 [4], q4mn5 [4];
  logic signed [7:0] q6sc5 [8];
  logic [15:0]       dd5, dmn5;
  logic [31:0]       yd5 [4];
  logic signed [15:0] bs5 [4][8];
  always_ff @(posedge clk) begin
    for (int q = 0; q < 4; q++)
      for (int k = 0; k < 8; k++) begin
        pp5[q][k][0] <= 18'(pr4[q][8*k])     + 18'(pr4[q][8*k + 1]) + 18'(pr4[q][8*k + 2]);
        pp5[q][k][1] <= 18'(pr4[q][8*k + 3]) + 18'(pr4[q][8*k + 4]) + 18'(pr4[q][8*k + 5]);
        pp5[q][k][2] <= 18'(pr4[q][8*k + 6]) + 18'(pr4[q][8*k + 7]);
      end
    m5    <= m4a;
    q4sc5 <= q4sc4a;
    q4mn5 <= q4mn4a;
    q6sc5 <= q6sc4a;
    dd5   <= dd4a;
    dmn5  <= dmn4a;
    yd5   <= yd4a;
    bs5   <= bs4a;
    if (!rst_n) m5.v <= 1'b0;
  end
  logic signed [18:0] g5p [4][8];
  logic signed [15:0] bs5p [4][8];
  meta_t              m5p;
  logic [5:0]         q4sc5p [4], q4mn5p [4];
  logic signed [7:0]  q6sc5p [8];
  logic [15:0]        dd5p, dmn5p;
  logic [31:0]        yd5p [4];
  always_ff @(posedge clk) begin
    for (int q = 0; q < 4; q++)
      for (int k = 0; k < 8; k++)
        g5p[q][k] <= 19'(pp5[q][k][0]) + 19'(pp5[q][k][1]) + 19'(pp5[q][k][2]);
    bs5p   <= bs5;
    m5p    <= m5;
    q4sc5p <= q4sc5;
    q4mn5p <= q4mn5;
    q6sc5p <= q6sc5;
    dd5p   <= dd5;
    dmn5p  <= dmn5;
    yd5p   <= yd5;
    if (!rst_n) m5p.v <= 1'b0;
  end
  logic signed [18:0] g5a [4][8];
  logic signed [27:0] gq5a [4][4];
  logic signed [23:0] bq5a [4][4];
  meta_t              m5a;
  logic [5:0]         q4sc5a [4], q4mn5a [4];
  logic signed [7:0]  q6sc5a [8];
  logic [15:0]        dd5a, dmn5a;
  logic [31:0]        yd5a [4];
  always_ff @(posedge clk) begin
    for (int q = 0; q < 4; q++) begin
      g5a[q] <= g5p[q];
      for (int jj = 0; jj < 4; jj++) begin
        gq5a[q][jj] <= 28'(g5p[q][2*jj] + g5p[q][2*jj+1]);
        bq5a[q][jj] <= 24'(bs5p[q][2*jj] + bs5p[q][2*jj+1]);
      end
    end
    m5a    <= m5p;
    q4sc5a <= q4sc5p;
    q4mn5a <= q4mn5p;
    q6sc5a <= q6sc5p;
    dd5a   <= dd5p;
    dmn5a  <= dmn5p;
    yd5a   <= yd5p;
    if (!rst_n) m5a.v <= 1'b0;
  end
  // c5b: scale products (Q4_K: sc_j * G_j, m_j * BS_j; Q6_K: sc_k * g_k), registered
  logic signed [27:0] pa5b [4][8];
  logic signed [23:0] pm5b [4][4];
  meta_t              m5b;
  logic [15:0]        dd5b, dmn5b;
  logic [31:0]        yd5b [4];
  always_ff @(posedge clk) begin
    for (int q = 0; q < 4; q++) begin
      if (mode == M_Q4K) begin
        for (int jj = 0; jj < 4; jj++) begin
          pa5b[q][jj]     <= 28'($signed({1'b0, q4sc5a[jj]})) * gq5a[q][jj];
          pa5b[q][jj + 4] <= 28'd0;
          pm5b[q][jj]     <= 24'($signed({1'b0, q4mn5a[jj]})) * bq5a[q][jj];
        end
      end else begin
        for (int k = 0; k < 8; k++) pa5b[q][k] <= 28'(q6sc5a[k]) * 28'(g5a[q][k]);
        for (int jj = 0; jj < 4; jj++) pm5b[q][jj] <= 24'd0;
      end
    end
    m5b   <= m5a;
    dd5b  <= dd5a;
    dmn5b <= dmn5a;
    yd5b  <= yd5a;
    if (!rst_n) m5b.v <= 1'b0;
  end
  // c5c: half integers (balanced sums)
  logic signed [27:0] xa [4];     // Q4_K: I_h ; Q6_K: S_h
  logic signed [23:0] xm [4];     // Q4_K: M_h
  always_comb begin
    for (int q = 0; q < 4; q++) begin
      // two levels of 3-input adders (the products come from DSP output registers)
      xa[q] = (pa5b[q][0] + pa5b[q][1] + pa5b[q][2]) + (pa5b[q][3] + pa5b[q][4] + pa5b[q][5]) +
              (pa5b[q][6] + pa5b[q][7]);
      xm[q] = (pm5b[q][0] + pm5b[q][1] + pm5b[q][2]) + pm5b[q][3];
    end
  end
  meta_t              m6;
  logic signed [27:0] xa6 [4];
  logic signed [23:0] xm6 [4];
  logic [15:0]        dd6, dmn6;
  logic [31:0]        yd6 [4];
  always_ff @(posedge clk) begin
    m6   <= m5b;
    xa6  <= xa;
    xm6  <= xm;
    dd6  <= dd5b;
    dmn6 <= dmn5b;
    yd6  <= yd5b;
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
  // the anchor of the term that enters tq this cycle (same case split as the tq registers above)
  wire [3:0] tq_tt_n = (m6.v && is_qk && m6.h) ? m6.tt : pm_tt;
  for (genvar q = 0; q < 4; q++) begin : g_tok
    assign em_tok[q] = is_qk ? 6'({tq_tt_n, 2'(q)}) : ((q == 0) ? fe_tok : 6'd0);
  end

  logic               k1_v, k1_first, k1_last;
  logic [1:0]         k1_slot;
  logic [3:0]         k1_tt;
  logic [24:0]        k1_row;
  logic [34:0]        k1_p1 [4];
  logic signed [29:0] k1_x [4];   // +-X (term sign applied here, not to the 64-bit product)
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
      k1_x[q]   <= (tq_d[15] ^ tq_yd[q][31] ^ tq_isM) ? -30'(tq_x[q]) : 30'(tq_x[q]);
      // shift = (Ed' - 1) + (Ey' - Emax + 32)
      k1_sh[q]  <= 10'(f16_exp1(tq_d)) - 10'sd1 + 10'($signed({2'b00, f32_exp1(tq_yd[q])})) - 10'($signed({2'b00, em_val[q]})) + 10'sd32;
      k1_em[q]  <= em_val[q];
    end
    if (!rst_n) k1_v <= 1'b0;
  end
  // k2a / k2: the 35 x 30 product spans several DSPs; one extra register after it (WP-2.2b
  // timing) lets the fitter pipeline the partial-product sum
  logic               k2a_v, k2a_first, k2a_last;
  logic [1:0]         k2a_slot;
  logic [3:0]         k2a_tt;
  logic [24:0]        k2a_row;
  logic signed [63:0] k2a_p2 [4];
  logic signed [9:0]  k2a_sh [4];
  logic [7:0]         k2a_em [4];
  always_ff @(posedge clk) begin
    k2a_v     <= k1_v;
    k2a_first <= k1_first;
    k2a_last  <= k1_last;
    k2a_slot  <= k1_slot;
    k2a_tt    <= k1_tt;
    k2a_row   <= k1_row;
    for (int q = 0; q < 4; q++) begin
      k2a_p2[q] <= 64'($signed({1'b0, k1_p1[q]})) * 64'(k1_x[q]);   // |p1| < 2^35, |X| <= 2^28: exact
      k2a_sh[q] <= k1_sh[q];
      k2a_em[q] <= k1_em[q];
    end
    if (!rst_n) k2a_v <= 1'b0;
  end
  logic               k2_v, k2_first, k2_last;
  logic [1:0]         k2_slot;
  logic [3:0]         k2_tt;
  logic [24:0]        k2_row;
  logic signed [63:0] k2_p2 [4];
  logic signed [9:0]  k2_sh [4];
  logic [7:0]         k2_em [4];
  always_ff @(posedge clk) begin
    k2_v     <= k2a_v;
    k2_first <= k2a_first;
    k2_last  <= k2a_last;
    k2_slot  <= k2a_slot;
    k2_tt    <= k2a_tt;
    k2_row   <= k2a_row;
    k2_p2    <= k2a_p2;
    k2_sh    <= k2a_sh;
    k2_em    <= k2a_em;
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
  (* ramstyle = "logic" *) logic signed [ACCQ_W-1:0] qacc [4][3];   // registers, not an inferred RAM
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
    fa = fa2;                                   // = a2[m2.t[1:0]]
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
  // f0: lane significands / exponent sums / signs registered, so the products start from
  // registers (WP-2.2b timing). One 24 x 24 DSP product per lane for both formats (WP-2.2b P1;
  // F32 and the BF16 modes are exclusive): the operands are the F32 significands or the BF16 ones
  // zero-extended, and the BF16 product is the low 16 bits of the DSP result.
  logic        f0_v, f0_first, f0_last;
  logic [5:0]  f0_t;
  logic [24:0] f0_row;
  logic [23:0] f0_da [36], f0_db [36];        // significands (24 x 24 DSP operands)
  logic [8:0]  f0_e [36];
  logic        f0_s [36], f0_ok [36];
  always_ff @(posedge clk) begin
    f0_v     <= m2.v && !is_qk;
    f0_first <= m2.first;
    f0_last  <= m2.last;
    f0_t     <= m2.t;
    f0_row   <= m2.row;
    for (int i = 0; i < 36; i++) begin
      f0_ok[i] <= flane_ok[i];
      f0_da[i] <= is_f32 ? f32_sig(fwf[i]) : {16'd0, bf16_sig(fwb[i])};
      f0_db[i] <= is_f32 ? f32_sig(fxf[i]) : {16'd0, bf16_sig(fxb[i])};
      if (is_f32) begin
        f0_e[i]  <= 9'(f32_exp1(fwf[i])) + 9'(f32_exp1(fxf[i]));
        f0_s[i]  <= fwf[i][31] ^ fxf[i][31];
      end else begin
        f0_e[i]  <= 9'(bf16_exp1(fwb[i])) + 9'(bf16_exp1(fxb[i]));
        f0_s[i]  <= fwb[i][15] ^ fxb[i][15];
      end
    end
    if (!rst_n) f0_v <= 1'b0;
  end
  // f1: products
  logic        f1_v, f1_first, f1_last;
  logic [5:0]  f1_t;
  logic [24:0] f1_row;
  // (WP-2.2b timing: the 24 x 24 product has its own operand and result registers, so it maps to
  // a DSP block with input and output registers; the lane-valid / mode select follows the result
  // registers, and the exponent of a non-zero product - a product is zero iff a factor is zero -
  // is registered here instead of a 48-bit zero test in front of the group-max tree)
  logic [47:0] f1_pd [36];
  logic        f1_okr [36];
  logic [47:0] f1_p [36];
  logic [8:0]  f1_e [36];
  logic [8:0]  f1_ee [36];
  logic        f1_s [36];
  always_ff @(posedge clk) begin
    f1_v     <= f0_v;
    f1_first <= f0_first;
    f1_last  <= f0_last;
    f1_t     <= f0_t;
    f1_row   <= f0_row;
    for (int i = 0; i < 36; i++) begin
      f1_pd[i]  <= 48'(f0_da[i]) * 48'(f0_db[i]);
      f1_okr[i] <= f0_ok[i];
      if (f0_ok[i] && f0_da[i] != 24'd0 && f0_db[i] != 24'd0)
        f1_ee[i] <= f0_e[i];
      else
        f1_ee[i] <= 9'd0;
      f1_e[i] <= f0_e[i];
      f1_s[i] <= f0_s[i];
    end
    if (!rst_n) f1_v <= 1'b0;
  end
  always_comb
    for (int i = 0; i < 36; i++)
      f1_p[i] = !f1_okr[i] ? 48'd0 : is_f32 ? f1_pd[i] : {f1_pd[i][15:0], 32'd0};
  // f1b: group max exponent of the non-zero products, first level (6 x max of 6, trees);
  // f2: max of the 6 partial maxima (WP-2.2b timing: was one 36-deep compare chain)
  logic [8:0] f1_pm [6];
  always_comb begin
    for (int k = 0; k < 6; k++) begin
      logic [8:0] a, b, c;
      a = (f1_ee[6*k]     > f1_ee[6*k + 1]) ? f1_ee[6*k]     : f1_ee[6*k + 1];
      b = (f1_ee[6*k + 2] > f1_ee[6*k + 3]) ? f1_ee[6*k + 2] : f1_ee[6*k + 3];
      c = (f1_ee[6*k + 4] > f1_ee[6*k + 5]) ? f1_ee[6*k + 4] : f1_ee[6*k + 5];
      a = (a > b) ? a : b;
      f1_pm[k] = (a > c) ? a : c;
    end
  end
  logic        f1b_v, f1b_first, f1b_last;
  logic [5:0]  f1b_t;
  logic [24:0] f1b_row;
  logic [47:0] f1b_p [36];
  logic [8:0]  f1b_e [36];
  logic        f1b_s [36];
  logic [8:0]  f1b_pm [6];
  always_ff @(posedge clk) begin
    f1b_v     <= f1_v;
    f1b_first <= f1_first;
    f1b_last  <= f1_last;
    f1b_t     <= f1_t;
    f1b_row   <= f1_row;
    f1b_p     <= f1_p;
    f1b_e     <= f1_e;
    f1b_s     <= f1_s;
    f1b_pm    <= f1_pm;
    if (!rst_n) f1b_v <= 1'b0;
  end
  logic [8:0] emax_g;
  always_comb begin
    logic [8:0] a, b, c;
    a = (f1b_pm[0] > f1b_pm[1]) ? f1b_pm[0] : f1b_pm[1];
    b = (f1b_pm[2] > f1b_pm[3]) ? f1b_pm[2] : f1b_pm[3];
    c = (f1b_pm[4] > f1b_pm[5]) ? f1b_pm[4] : f1b_pm[5];
    a = (a > b) ? a : b;
    emax_g = (a > c) ? a : c;
  end
  logic        f2_v, f2_first, f2_last;
  logic [5:0]  f2_t;
  logic [24:0] f2_row;
  logic [47:0] f2_p [36];
  logic [8:0]  f2_d [36];
  logic        f2_s [36];
  logic [8:0]  f2_eg;
  always_ff @(posedge clk) begin
    f2_v     <= f1b_v;
    f2_first <= f1b_first;
    f2_last  <= f1b_last;
    f2_t     <= f1b_t;
    f2_row   <= f1b_row;
    f2_eg    <= emax_g;
    for (int i = 0; i < 36; i++) begin
      f2_p[i] <= f1b_p[i];
      f2_d[i] <= emax_g - f1b_e[i];
      f2_s[i] <= f1b_s[i];
    end
    if (!rst_n) f2_v <= 1'b0;
  end
  // f3c / f3a: align to the group exponent with 16 guard bits, as a 16-bit-granular shift (f3c,
  // zero for d >= 64) and a 0..15 shift (f3a) (WP-2.2b timing: was one 64-bit barrel shift);
  // f3: apply the sign (signed, 65 b)
  logic [63:0] f3c_al [36];
  logic [3:0]  f3c_d [36];
  logic        f3c_s [36];
  logic        f3c_v, f3c_first, f3c_last;
  logic [5:0]  f3c_t;
  logic [24:0] f3c_row;
  logic [8:0]  f3c_eg;
  always_ff @(posedge clk) begin
    for (int i = 0; i < 36; i++) begin
      f3c_al[i] <= (f2_d[i] >= 9'd64) ? 64'd0 : ({f2_p[i], 16'd0} >> {f2_d[i][5:4], 4'd0});
      f3c_d[i]  <= f2_d[i][3:0];
      f3c_s[i]  <= f2_s[i];
    end
    f3c_v     <= f2_v;
    f3c_first <= f2_first;
    f3c_last  <= f2_last;
    f3c_t     <= f2_t;
    f3c_row   <= f2_row;
    f3c_eg    <= f2_eg;
    if (!rst_n) f3c_v <= 1'b0;
  end
  logic [63:0] f3a_al [36];
  logic        f3a_s [36];
  logic        f3a_v, f3a_first, f3a_last;
  logic [5:0]  f3a_t;
  logic [24:0] f3a_row;
  logic [8:0]  f3a_eg;
  always_ff @(posedge clk) begin
    for (int i = 0; i < 36; i++) begin
      f3a_al[i] <= f3c_al[i] >> f3c_d[i];
      f3a_s[i]  <= f3c_s[i];
    end
    f3a_v     <= f3c_v;
    f3a_first <= f3c_first;
    f3a_last  <= f3c_last;
    f3a_t     <= f3c_t;
    f3a_row   <= f3c_row;
    f3a_eg    <= f3c_eg;
    if (!rst_n) f3a_v <= 1'b0;
  end
  logic signed [64:0] f3_a [36];
  logic        f3_v, f3_first, f3_last;
  logic [5:0]  f3_t;
  logic [24:0] f3_row;
  logic [8:0]  f3_eg;
  always_ff @(posedge clk) begin
    for (int i = 0; i < 36; i++)
      f3_a[i] <= f3a_s[i] ? -$signed({1'b0, f3a_al[i]}) : $signed({1'b0, f3a_al[i]});
    f3_v     <= f3a_v;
    f3_first <= f3a_first;
    f3_last  <= f3a_last;
    f3_t     <= f3a_t;
    f3_row   <= f3a_row;
    f3_eg    <= f3a_eg;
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
      logic signed [67:0] a [6];
      for (int l = 0; l < 6; l++) a[l] = 68'(f3_a[6*k + l]);
      f4_ps[k] <= (a[0] + a[1] + a[2]) + (a[3] + a[4] + a[5]);         // 3-input adders (WP-2.2b)
    end
    f4_v     <= f3_v;
    f4_first <= f3_first;
    f4_last  <= f3_last;
    f4_t     <= f3_t;
    f4_row   <= f3_row;
    f4_eg    <= f3_eg;
    if (!rst_n) f4_v <= 1'b0;
  end
  // f5: group sum; window placement amount (the token anchor Emax_x(t) is read here).
  // Placement into the 384-bit token window: sh = Eg - Emax_x(t) + 51; x << sh (sh >= 0), x >>> -sh
  // (-72 < sh < 0), else 0 == bits [72 +: 384] of sext456(x) << t, t = sh + 72 (t <= 0: 0), done as
  // a 32-bit-granular shift (f6a) and a 0..31 shift (f6) (WP-2.2b timing: was one stage).
  logic signed [70:0] f5_v_sum;
  logic        f5_v, f5_first, f5_last;
  logic [5:0]  f5_t;
  logic [24:0] f5_row;
  logic signed [10:0] f5_tsh;      // t = sh + 72
  logic [7:0]  f5_em;
  assign fe_tok = f3_t;          // em_val[0] (registered lookup) is then aligned with f4_t
  always_ff @(posedge clk) begin
    f5_v_sum <= (71'(f4_ps[0]) + 71'(f4_ps[1]) + 71'(f4_ps[2])) +
                (71'(f4_ps[3]) + 71'(f4_ps[4]) + 71'(f4_ps[5]));
    f5_tsh   <= 11'($signed({2'b00, f4_eg})) - 11'($signed({3'b000, em_val[0]})) + 11'sd123;
    f5_em    <= em_val[0];
    f5_v     <= f4_v;
    f5_first <= f4_first;
    f5_last  <= f4_last;
    f5_t     <= f4_t;
    f5_row   <= f4_row;
    if (!rst_n) f5_v <= 1'b0;
  end
  // f6a: y = sext456(x) << (32 * floor(t / 32)), bits [41 +: 415] kept (all the fine stage needs)
  localparam int XW6 = ACCF_W + 72;
  logic [414:0] f6a_y;
  logic [4:0]   f6a_lo;
  logic        f6a_v, f6a_first, f6a_last;
  logic [5:0]  f6a_t;
  logic [24:0] f6a_row;
  logic [7:0]  f6a_em;
  always_ff @(posedge clk) begin
    logic [XW6-1:0] xe, y;
    xe = XW6'(f5_v_sum);                       // sign-extended
    y  = '0;
    if (f5_tsh > 11'sd0)
      for (int h = 0; h < (XW6 + 31) / 32; h++) if (f5_tsh[9:5] == 5'(h)) y = xe << (32 * h);
    f6a_y     <= y[41 +: 415];
    f6a_lo    <= (f5_tsh > 11'sd0) ? f5_tsh[4:0] : 5'd0;
    f6a_v     <= f5_v;
    f6a_first <= f5_first;
    f6a_last  <= f5_last;
    f6a_t     <= f5_t;
    f6a_row   <= f5_row;
    f6a_em    <= f5_em;
    if (!rst_n) f6a_v <= 1'b0;
  end
  // f6: bits [72 +: 384] of y << lo = y[72 - lo +: 384]
  logic signed [ACCF_W-1:0] f6_t;
  logic        f6_v, f6_first, f6_last;
  logic [5:0]  f6_tok;
  logic [24:0] f6_row;
  logic [7:0]  f6_em;
  always_ff @(posedge clk) begin
    f6_t     <= ACCF_W'(f6a_y >> (6'd31 - {1'b0, f6a_lo}));
    f6_v     <= f6a_v;
    f6_first <= f6a_first;
    f6_last  <= f6a_last;
    f6_tok   <= f6a_t;
    f6_row   <= f6a_row;
    f6_em    <= f6a_em;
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
  // |rsum|: two's complement negate (invert + 1) in 4 x 96-bit carry-pipelined stages
  logic              za_v [1:4], za_sg [1:4], za_cy [1:4];
  logic [ACCF_W-1:0] za_x [1:4], za_m [1:4];
  logic [5:0]        za_tok [1:4];
  logic [24:0]       za_row [1:4];
  logic [7:0]        za_em [1:4];
  for (genvar k = 0; k < 4; k++) begin : g_abs
    logic [ACCF_W-1:0] i_x, i_m;
    logic              i_cy, i_v, i_sg;
    logic [5:0]        i_tok;
    logic [24:0]       i_row;
    logic [7:0]        i_em;
    if (k == 0) begin : g_in0
      assign i_sg = rsum[4][ACCF_W-1];
      assign i_x  = rsum[4] ^ {ACCF_W{rsum[4][ACCF_W-1]}};
      assign i_m  = '0;
      assign i_cy = rsum[4][ACCF_W-1];
      assign i_v  = rv[4]; assign i_tok = rtok[4]; assign i_row = rrow[4]; assign i_em = rem[4];
    end else begin : g_ink
      assign i_sg = za_sg[k]; assign i_x = za_x[k]; assign i_m = za_m[k]; assign i_cy = za_cy[k];
      assign i_v  = za_v[k]; assign i_tok = za_tok[k]; assign i_row = za_row[k]; assign i_em = za_em[k];
    end
    always_ff @(posedge clk) begin
      logic [SEG:0] part;
      part = {1'b0, i_x[SEG*k +: SEG]} + {{SEG{1'b0}}, i_cy};
      za_m[k+1]   <= i_m;
      za_m[k+1][SEG*k +: SEG] <= part[SEG-1:0];
      za_cy[k+1]  <= part[SEG];
      za_x[k+1]   <= i_x;
      za_sg[k+1]  <= i_sg;
      za_v[k+1]   <= i_v;
      za_tok[k+1] <= i_tok;
      za_row[k+1] <= i_row;
      za_em[k+1]  <= i_em;
      if (!rst_n) za_v[k+1] <= 1'b0;
    end
  end
  wire              fz_v   = za_v[4];
  wire [ACCF_W-1:0] fz_mag = za_m[4];
  wire              fz_sgn = za_sg[4];
  wire [5:0]        fz_tok = za_tok[4];
  wire [24:0]       fz_row = za_row[4];
  wire [7:0]        fz_em  = za_em[4];

  // ======================================================================================
  // conversion to FP32 (Q-K: W = 136, f0 = Emax - 206; FP: W = 384, f0 = Emax - 367)
  // ======================================================================================
  // Q-K: lane select register, then |a| in 2 x 68-bit carry-pipelined stages
  localparam int QH = ACCQ_W / 2;
  logic                 qa_v;
  logic [ACCQ_W-1:0]    qa_a;
  logic [5:0]           qa_tok;
  logic [24:0]          qa_row;
  logic [7:0]           qa_em;
  always_ff @(posedge clk) begin
    qa_v   <= qsel_v;
    qa_a   <= qf_dout[qsel][QE_W-1 -: ACCQ_W];
    qa_tok <= qf_dout[qsel][8 + 25 +: 6];
    qa_row <= qf_dout[qsel][8 +: 25];
    qa_em  <= qf_dout[qsel][7:0];
    if (!rst_n) qa_v <= 1'b0;
  end
  logic                 qb_v, qb_sg, qb_cy;
  logic [ACCQ_W-1:0]    qb_x;
  logic [QH-1:0]        qb_lo;
  logic [5:0]           qb_tok;
  logic [24:0]          qb_row;
  logic [7:0]           qb_em;
  always_ff @(posedge clk) begin
    logic [QH:0] part;
    logic [ACCQ_W-1:0] x;
    x = qa_a ^ {ACCQ_W{qa_a[ACCQ_W-1]}};
    part = {1'b0, x[QH-1:0]} + {{QH{1'b0}}, qa_a[ACCQ_W-1]};
    qb_v   <= qa_v;
    qb_sg  <= qa_a[ACCQ_W-1];
    qb_x   <= x;
    qb_lo  <= part[QH-1:0];
    qb_cy  <= part[QH];
    qb_tok <= qa_tok;
    qb_row <= qa_row;
    qb_em  <= qa_em;
    if (!rst_n) qb_v <= 1'b0;
  end
  logic                 cq_v, cq_sgn;
  logic [ACCQ_W-1:0]    cq_mag;
  logic [5:0]           cq_tok;
  logic [24:0]          cq_row;
  logic signed [13:0]   cq_f0;
  always_ff @(posedge clk) begin
    cq_v   <= qb_v;
    cq_sgn <= qb_sg;
    cq_mag <= {qb_x[ACCQ_W-1:QH] + {{(ACCQ_W-QH-1){1'b0}}, qb_cy}, qb_lo};
    cq_tok <= qb_tok;
    cq_row <= qb_row;
    cq_f0  <= 14'($signed({6'd0, qb_em})) - 14'sd206;
    if (!rst_n) cq_v <= 1'b0;
  end
  // 4-stage normalize / round (tf_fx_round_f32_p4, bit-identical to tf_fx_round_f32)
  logic        cq_ov;
  logic [31:0] cq_res;
  tf_fx_round_f32_p4 #(.W(ACCQ_W), .EW(14)) u_cvq (
    .clk(clk), .rst_n(rst_n), .in_valid(cq_v), .mag(cq_mag), .sign(cq_sgn), .f0(cq_f0), .sticky_in(1'b0),
    .force_en(1'b0), .force_val(32'd0), .out_valid(cq_ov), .res(cq_res)
  );
  logic        cf_ov;
  logic [31:0] cf_res;
  logic signed [13:0] cf_f0;
  always_comb cf_f0 = 14'($signed({6'd0, fz_em})) - 14'sd367;
  tf_fx_round_f32_p4 #(.W(ACCF_W), .EW(14)) u_cvf (
    .clk(clk), .rst_n(rst_n), .in_valid(fz_v), .mag(fz_mag), .sign(fz_sgn), .f0(cf_f0), .sticky_in(1'b0),
    .force_en(1'b0), .force_val(32'd0), .out_valid(cf_ov), .res(cf_res)
  );
  logic [5:0]  ctq [4], ctf [4];
  logic [24:0] crq [4], crf [4];
  always_ff @(posedge clk) begin
    ctq[0] <= cq_tok; crq[0] <= cq_row;
    ctf[0] <= fz_tok; crf[0] <= fz_row;
    for (int i = 1; i < 4; i++) begin
      ctq[i] <= ctq[i-1]; crq[i] <= crq[i-1];
      ctf[i] <= ctf[i-1]; crf[i] <= crf[i-1];
    end
  end
  always_comb begin
    res_valid = cq_ov | cf_ov;
    res_val   = cq_ov ? cq_res : cf_res;
    res_tok   = cq_ov ? ctq[3] : ctf[3];
    res_row   = cq_ov ? crq[3] : crf[3];
  end

  // ======================================================================================
  // busy / done
  // ======================================================================================
  logic [31:0] hist;
  logic        any_v;
  always_comb begin
    any_v = run | u_busy | mp_any | m3.v | m4.v | m4i.v | m4a.v | m5.v | m5p.v | m5a.v | m5b.v | m6.v | tq_v | pm_v | k1_v |
            k2a_v | k2_v | k3_v | qd_push |
            qsel_v | qa_v | qb_v | cq_v | cq_ov | fb_v | f0_v | f1_v | f1b_v | f2_v | f3c_v | f3a_v | f3_v | f4_v | f5_v | f6a_v | f6_v |
            rv0 | cf_ov;
    for (int k = 1; k <= 4; k++) any_v = any_v | rv[k] | za_v[k];   // (rounder stages: < 32-cycle hist)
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
