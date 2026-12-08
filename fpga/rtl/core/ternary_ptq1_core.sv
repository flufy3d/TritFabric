// TritFabric WP-2.2a - PTQ1_0 ternary engine (one per DDR channel).
//
// Data: 25-word bundles of 64 BlockPTQ1_0 (28 B: qs[24] base-3 5 trits/byte, qh[2] 4 trits/byte,
// fp16 d), block-major / row-minor, rpb = 64 / nb rows per bundle (nb = K / 128 blocks per row).
// Every cycle the engine takes one 112-byte group = 4 consecutive blocks, which always share one
// column j (rpb is a multiple of 4), against one Q8_0 activation line per token lane:
//     K = 2048: group g = column g, rows 0..3        (rps = 1 row slot per lane)
//     K = 1024: column g/2, rows 4(g%2) + 0..3       (rps = 2)
//     K =  512: column g/4, rows 4(g%4) + 0..3       (rps = 4)
// so 4 blocks x 128 trits x B_TILE = 4 tokens = 2048 ternary MACs / cycle / channel; a bundle
// takes 16 cycles per token tile (1.56 words / cycle: DDR-bound at B <= 4). For B > 4 the
// bundle is replayed from the ring for each 4-token tile (every DDR byte is read once).
//
// Exact arithmetic (= WP-2.1 DSP model, one final rounding):
//   isum_s   = sum_{32} trit * q8              exact (adder trees, no DSP)
//   V        = sum_s isum_s * A_s              A_s = sig(d_x,s) << (ex'_s - ex'_lo) (from the line)
//   T        = (V * sig(d_w)) << (ex'_lo + ex'_w - 2)   in units of 2^-48, |T| < 2^94
//   acc_row  = sum_columns T  (104-bit exact)  -> FP32 RNE (f0 = -48)
// which is exactly sum_s isum_s * d_w * d_x,s. ex' = max(fp16 exponent field, 1).

`default_nettype none

module ternary_ptq1_core #(
  parameter int ACC_W = 104
) (
  input  wire logic          clk,
  input  wire logic          rst_n,
  // command (static while busy)
  input  wire logic          start,
  input  wire logic [1:0]    kmode,        // 0: K=2048, 1: K=1024, 2: K=512
  input  wire logic [15:0]   n_bundles,
  input  wire logic [24:0]   rows,         // valid rows of this run (row index < rows)
  input  wire logic [6:0]    n_tok,        // B
  input  wire logic [31:0]   ring_base,    // absolute ring word of bundle 0
  input  wire logic [8:0]    act_base,     // activation line base (lines per token = nb)
  input  wire logic          gu_mode,      // fused G/U: bundle n = proj (n & 1), rows 4(n >> 1)..
  output logic               busy,
  output logic               done,         // pulse: last result emitted
  // ring window port
  input  wire logic [31:0]   avail,
  output logic               win_req,
  output logic [31:0]        win_base,
  input  wire logic          win_valid,
  input  wire logic [2303:0] win_data,
  output logic [31:0]        rel,          // words below are no longer needed (absolute)
  // activation lines (bank q = token lane q)
  output logic               act_re,
  output logic [8:0]         act_addr,
  input  wire logic [1199:0] act_rdata [4],
  // results: up to 4 consecutive rows (lanes) of one token per cycle
  output logic               res_valid,
  output logic [3:0]         res_mask,
  output logic [5:0]         res_tok,
  output logic [24:0]        res_row0,
  output logic               res_proj,
  output logic [31:0]        res_val [4]
);
  import tf_core_pkg::*;

  // ---- static group geometry inside a 1800-byte bundle -------------------------------------
  function automatic int g_word(input int g);  return (112 * g) / 72; endfunction
  function automatic int g_off(input int g);   return (112 * g) % 72; endfunction
  function automatic int g_span(input int g);  return ((112 * g + 111) / 72) - g_word(g) + 1; endfunction

  // ---- sequencer ---------------------------------------------------------------------------
  logic [2:0]  rps;          // row slots per lane: 1, 2, 4
  logic [4:0]  nb;           // columns per row: 16, 8, 4
  logic [5:0]  rpb;          // rows per bundle
  always_comb begin
    case (kmode)
      2'd1:    begin rps = 3'd2; nb = 5'd8;  rpb = 6'd8;  end
      2'd2:    begin rps = 3'd4; nb = 5'd4;  rpb = 6'd16; end
      default: begin rps = 3'd1; nb = 5'd16; rpb = 6'd4;  end
    endcase
  end

  logic        run;
  logic [15:0] bn;           // bundle
  logic [3:0]  g;            // group
  logic [3:0]  tt;           // token tile
  logic [3:0]  n_tiles;
  logic [31:0] bund_base;    // ring word of bundle bn
  logic [4:0]  gw;
  logic [1:0]  gsp;
  logic [6:0]  goff8;        // byte offset / 8 (0..8)
  always_comb begin
    gw = 5'(g_word(0));
    gsp = 2'(g_span(0));
    goff8 = 7'(g_off(0) / 8);
    for (int i = 0; i < 16; i++) if (g == 4'(i)) begin
      gw    = 5'(g_word(i));
      gsp   = 2'(g_span(i));
      goff8 = 7'(g_off(i) / 8);
    end
  end
  // Issue test (WP-2.2b timing): room = avail - bund_base is registered (kept consistent with
  // bund_base; avail one cycle stale = conservative), so the test is a short compare against the
  // group's last word: avail - (bund_base + gw + gsp) >= 0  <=>  room >= 0 and room >= gw + gsp.
  logic signed [31:0] room;
  logic [31:0]        bund_next;  // bund_base + 25
  wire  [5:0]         g_need = 6'(gw) + 6'(gsp);
  wire        can_issue = run && !room[31] && (room[30:0] >= 31'(g_need));
  wire [3:0]  gcol = (rps == 3'd4) ? {2'b00, g[3:2]} : (rps == 3'd2) ? {1'b0, g[3:1]} : g;
  wire [1:0]  gslot = (rps == 3'd4) ? g[1:0] : (rps == 3'd2) ? {1'b0, g[0]} : 2'd0;
  wire        g_last_grp = (g == 4'd15);
  wire        t_last = (tt == n_tiles - 4'd1);

  always_ff @(posedge clk) begin
    if (start) begin
      run       <= (n_bundles != 16'd0);
      bn        <= 16'd0;
      g         <= 4'd0;
      tt        <= 4'd0;
      n_tiles   <= 4'((n_tok + 7'd3) >> 2);
      bund_base <= ring_base;
      bund_next <= ring_base + 32'd25;
      rel       <= ring_base;
      room      <= $signed(avail - ring_base);
    end else if (can_issue) begin
      g <= g + 4'd1;
      if (g_last_grp) begin
        if (t_last) begin
          tt <= 4'd0;
          bn <= bn + 16'd1;
          bund_base <= bund_next;
          bund_next <= bund_next + 32'd25;
          rel <= bund_next;                        // whole bundle consumed by all tiles
          if (bn == n_bundles - 16'd1) run <= 1'b0;
        end else begin
          tt <= tt + 4'd1;
        end
      end
    end
    // room follows bund_base: parallel differences, selected by the next-state case
    if (!start) room <= (can_issue && g_last_grp && t_last) ? $signed(avail - bund_next) : $signed(avail - bund_base);
    if (!rst_n) begin
      run <= 1'b0;
      rel <= 32'd0;
    end
  end

  assign win_req  = can_issue;
  assign win_base = bund_base + 32'(gw);
  assign act_re   = can_issue;
  // tt * nb: nb = 16 / 8 / 4 is a power of two (a shift; was a DSP product in front of the banks)
  wire [8:0] tt_nb = (kmode == 2'd1) ? {2'b00, tt, 3'b000} : (kmode == 2'd2) ? {3'b000, tt, 2'b00} : {1'b0, tt, 4'b0000};
  assign act_addr = act_base + tt_nb + 9'(gcol);

  // metadata pipeline: issue (c0) -> window data at c0 + WIN_LAT (called c2 below: the window and
  // the activation lines arrive through the hop registers of tf_matrix_core, see tf_core_pkg)
  typedef struct packed {
    logic        v;
    logic [6:0]  off8;
    logic        first;      // column 0 of the row
    logic        last;       // last column of the row
    logic [1:0]  slot;
    logic [3:0]  tt;
    logic [24:0] row0;       // row of lane 0 for this slot
    logic        proj;
  } meta_t;
  meta_t m0, m2;
  meta_t mp [WIN_LAT];
  logic  mp_any;
  always_comb begin
    m0.v     = can_issue;
    m0.off8  = goff8;
    m0.first = (gcol == 4'd0);
    m0.last  = (gcol == 4'(nb - 5'd1));
    m0.slot  = gslot;
    m0.tt    = tt;
    // bn * rpb: rpb = 4 / 8 / 16 (a shift; a DSP product would absorb bn as its input register)
    m0.row0  = gu_mode ? 25'({bn[15:1], 2'b00}) :
               ((kmode == 2'd1) ? 25'({bn, 3'b000}) : (kmode == 2'd2) ? 25'({bn, 4'b0000}) : 25'({bn, 2'b00})) +
               25'({gslot, 2'b00});
    m0.proj  = gu_mode & bn[0];
  end
  always_ff @(posedge clk) begin
    mp[0] <= m0;
    for (int k = 1; k < WIN_LAT; k++) mp[k] <= mp[k-1];
    if (!rst_n) for (int k = 0; k < WIN_LAT; k++) mp[k].v <= 1'b0;
  end
  assign m2 = mp[WIN_LAT-1];
  always_comb begin
    mp_any = 1'b0;
    for (int k = 0; k < WIN_LAT; k++) mp_any |= mp[k].v;
  end
  // activation lines arrive one cycle before the window: hold one cycle to meet it at c2
  logic [1199:0] act_c2 [4];
  always_ff @(posedge clk) for (int q = 0; q < 4; q++) act_c2[q] <= act_rdata[q];

  // ---- c2: group extraction (9 byte offsets, 8-byte granular) ------------------------------
  logic [895:0] grp;
  always_comb begin
    grp = win_data[895:0];
    for (int o = 0; o <= 8; o++) if (m2.off8 == 7'(o)) grp = win_data[64*o +: 896];
  end
  meta_t         m3;
  logic [895:0]  grp3;
  logic [1199:0] act3 [4];
  always_ff @(posedge clk) begin
    m3   <= m2;
    grp3 <= grp;
    for (int q = 0; q < 4; q++) act3[q] <= act_c2[q];
    if (!rst_n) m3.v <= 1'b0;
  end

  // ---- c3: trit decode, weight scale -------------------------------------------------------
  logic [1:0]  tc [4][128];     // {neg, nz}
  logic [15:0] dw [4];
  always_comb begin
    for (int i = 0; i < 4; i++) begin
      for (int e = 0; e < 128; e++)
        tc[i][e] = ptq1_trit(grp3[8*(28*i + ptq1_elem_byte(e)) +: 8], ptq1_elem_pow(e));
      dw[i] = grp3[8*(28*i + 26) +: 16];
    end
  end
  meta_t         m4;
  logic [1:0]    tc4 [4][128];
  logic [15:0]   dw4 [4];
  logic [1199:0] act4 [4];
  always_ff @(posedge clk) begin
    m4  <= m3;
    tc4 <= tc;
    dw4 <= dw;
    for (int q = 0; q < 4; q++) act4[q] <= act3[q];
    if (!rst_n) m4.v <= 1'b0;
  end

  // ---- c4/c5: ternary adder trees: isum[i][q][s] -------------------------------------------
  logic signed [11:0] ps8 [4][4][4][4];   // [lane][tok][sub][oct] partial sums of 8 terms
  always_comb begin
    for (int i = 0; i < 4; i++)
      for (int q = 0; q < 4; q++)
        for (int s = 0; s < 4; s++)
          for (int o = 0; o < 4; o++) begin
            // WP-2.2b timing: -y = ~y + 1, so the 8 terms are y / ~y / 0 (no per-term negation
            // carry) plus the count of negated terms; 9 operands = two levels of 3-input adders
            // (was an 8-deep add / sub chain, then a 3-level tree of negated terms). |sum| <= 1024.
            logic signed [11:0] v [8];
            logic [3:0]         nneg;
            nneg = 4'd0;
            for (int l = 0; l < 8; l++) begin
              logic signed [7:0] y;
              logic [1:0] c;
              y = act4[q][8*(32*s + 8*o + l) +: 8];
              c = tc4[i][32*s + 8*o + l];
              v[l] = !c[0] ? 12'sd0 : c[1] ? ~12'(y) : 12'(y);
              nneg = nneg + 4'(c[0] & c[1]);
            end
            ps8[i][q][s][o] = (v[0] + v[1] + v[2]) + (v[3] + v[4] + v[5]) + (v[6] + v[7] + 12'($signed({1'b0, nneg})));
          end
  end
  meta_t              m5;
  logic signed [11:0] ps5 [4][4][4][4];
  logic [15:0]        dw5 [4];
  logic [168:0]       asc5 [4];           // A_0..A_3 (41 b each) + ex'_lo (5 b) of each token line
  always_ff @(posedge clk) begin
    m5  <= m4;
    ps5 <= ps8;
    dw5 <= dw4;
    for (int q = 0; q < 4; q++) asc5[q] <= act4[q][Q80_A_LSB +: 169];
    if (!rst_n) m5.v <= 1'b0;
  end

  // c5b (WP-2.2b timing): the slot sum isum = sum of the 4 octet sums is split over two stages:
  // c5b registers the two half sums (one adder level each), c6 adds them (one adder level).
  // Synthesis packs the register in front of a product into the DSP input register: with a plain
  // isum5b -> isum6 copy it absorbed both and the whole 4-input sum ended in the DSP (P1: -0.15 ns,
  // 5.8 ns of logic + routing); now at most one 2-input adder can end there.
  meta_t              m5b;
  logic signed [12:0] ih5b [4][4][4][2];     // |.| <= 2 * 1024
  logic [15:0]        dw5b [4];
  logic [168:0]       asc5b [4];
  always_ff @(posedge clk) begin
    for (int i = 0; i < 4; i++)
      for (int q = 0; q < 4; q++)
        for (int s = 0; s < 4; s++) begin
          ih5b[i][q][s][0] <= 13'(ps5[i][q][s][0]) + 13'(ps5[i][q][s][1]);
          ih5b[i][q][s][1] <= 13'(ps5[i][q][s][2]) + 13'(ps5[i][q][s][3]);
        end
    m5b    <= m5;
    dw5b   <= dw5;
    asc5b  <= asc5;
    if (!rst_n) m5b.v <= 1'b0;
  end
  meta_t              m6;
  logic signed [13:0] isum6 [4][4][4];       // isum_s, |.| <= 4096; DSP input register of c6
  logic [15:0]        dw6 [4];
  logic [168:0]       asc6 [4];
  always_ff @(posedge clk) begin
    for (int i = 0; i < 4; i++)
      for (int q = 0; q < 4; q++)
        for (int s = 0; s < 4; s++)
          isum6[i][q][s] <= 14'(ih5b[i][q][s][0]) + 14'(ih5b[i][q][s][1]);
    m6    <= m5b;
    dw6   <= dw5b;
    asc6  <= asc5b;
    if (!rst_n) m6.v <= 1'b0;
  end

  // ---- c6: P_s = isum_s * A_s (DSP), c7: V = sum_s P_s ---------------------------------------
  // (WP-2.2b timing: the 14 x 41 and 57 x 13 products get one extra register after them, c6a /
  // c8a, so the fitter can pipeline their multi-DSP partial-product sums)
  logic signed [54:0] prod6a [4][4][4];
  meta_t              m6a;
  logic [15:0]        dw6a [4];
  logic [4:0]         exlo6a [4];
  always_ff @(posedge clk) begin
    for (int i = 0; i < 4; i++)
      for (int q = 0; q < 4; q++)
        for (int s = 0; s < 4; s++)
          prod6a[i][q][s] <= 55'(isum6[i][q][s]) * 55'($signed(asc6[q][41*s +: 41]));
    for (int q = 0; q < 4; q++) exlo6a[q] <= asc6[q][164 +: 5];
    m6a  <= m6;
    dw6a <= dw6;
    if (!rst_n) m6a.v <= 1'b0;
  end
  logic signed [54:0] prod7 [4][4][4];
  meta_t              m7;
  logic [15:0]        dw7 [4];
  logic [4:0]         exlo7 [4];
  always_ff @(posedge clk) begin
    prod7 <= prod6a;
    exlo7 <= exlo6a;
    m7    <= m6a;
    dw7   <= dw6a;
    if (!rst_n) m7.v <= 1'b0;
  end
  // c7b (WP-2.2b timing): V and +-sig(d_w) are registered in ALMs first; vsum8 / sw8 are then
  // the DSP input registers of the c8 product
  logic signed [56:0] vsum7b [4][4];
  meta_t              m7b;
  logic [15:0]        dw7b [4];
  logic signed [12:0] sw7b [4];
  logic [4:0]         exlo7b [4];
  always_ff @(posedge clk) begin
    for (int i = 0; i < 4; i++) begin
      for (int q = 0; q < 4; q++)
        vsum7b[i][q] <= (57'(prod7[i][q][0]) + 57'(prod7[i][q][1])) + (57'(prod7[i][q][2]) + 57'(prod7[i][q][3]));
      sw7b[i] <= dw7[i][15] ? -13'($signed({2'b00, f16_sig(dw7[i])})) : 13'($signed({2'b00, f16_sig(dw7[i])}));
    end
    m7b    <= m7;
    dw7b   <= dw7;
    exlo7b <= exlo7;
    if (!rst_n) m7b.v <= 1'b0;
  end
  logic signed [56:0] vsum8 [4][4];
  meta_t              m8;
  logic [15:0]        dw8 [4];
  logic signed [12:0] sw8 [4];            // +-sig(d_w), registered ahead of the c8 product
  logic [4:0]         exlo8 [4];
  always_ff @(posedge clk) begin
    vsum8 <= vsum7b;
    sw8   <= sw7b;
    m8    <= m7b;
    dw8   <= dw7b;
    exlo8 <= exlo7b;
    if (!rst_n) m8.v <= 1'b0;
  end

  // ---- c8: W = V * sig(d_w) (signed), shift amount ------------------------------------------
  logic signed [68:0] w8a [4][4];
  logic [5:0]         sh8a [4][4];
  meta_t              m8a;
  always_ff @(posedge clk) begin
    for (int i = 0; i < 4; i++) begin
      for (int q = 0; q < 4; q++) begin
        w8a[i][q]  <= 69'(vsum8[i][q]) * 69'(sw8[i]);
        sh8a[i][q] <= 6'(exlo8[q]) + 6'(f16_exp1(dw8[i])) - 6'd2;
      end
    end
    m8a <= m8;
    if (!rst_n) m8a.v <= 1'b0;
  end
  logic signed [68:0] w9 [4][4];
  logic [5:0]         sh9 [4][4];
  meta_t              m9;
  always_ff @(posedge clk) begin
    w9  <= w8a;
    sh9 <= sh8a;
    m9  <= m8a;
    if (!rst_n) m9.v <= 1'b0;
  end

  // ---- c9: T = W << sh (units of 2^-48) -----------------------------------------------------
  logic signed [ACC_W-1:0] t10 [4][4];
  meta_t                   m10;
  always_ff @(posedge clk) begin
    for (int i = 0; i < 4; i++)
      for (int q = 0; q < 4; q++)
        t10[i][q] <= ACC_W'(w9[i][q]) <<< sh9[i][q];
    m10 <= m9;
    if (!rst_n) m10.v <= 1'b0;
  end

  // ---- c10: accumulate per (lane, token, slot); completed rows -> done bank ----------------
  // registers (ramstyle "logic"): Quartus otherwise infers 4-deep x 1664-bit M20K memories with an
  // unregistered read inside the accumulate loop (WP-2.2b timing)
  (* ramstyle = "logic" *) logic signed [ACC_W-1:0] acc  [4][4][4];   // [lane][tok][slot]
  (* ramstyle = "logic" *) logic signed [ACC_W-1:0] dbank[4][4][4];   // [lane][slot][tok]
  logic [3:0]              dmeta_tt   [4];   // per slot
  logic [24:0]             dmeta_row0 [4];
  logic                    dmeta_proj [4];
  logic [4:0]              d_cnt;            // completed, not yet drained entries (per lane)
  logic [1:0]              d_s, d_q;
  wire                     d_pop = (d_cnt != 5'd0);
  always_ff @(posedge clk) begin
    if (m10.v) begin
      for (int i = 0; i < 4; i++)
        for (int q = 0; q < 4; q++) begin
          logic signed [ACC_W-1:0] nv;
          nv = m10.first ? t10[i][q] : acc[i][q][m10.slot] + t10[i][q];
          acc[i][q][m10.slot] <= nv;
          if (m10.last) dbank[i][m10.slot][q] <= nv;
        end
      if (m10.last) begin
        dmeta_tt[m10.slot]   <= m10.tt;
        dmeta_row0[m10.slot] <= m10.row0;
        dmeta_proj[m10.slot] <= m10.proj;
      end
    end
    d_cnt <= d_cnt + ((m10.v && m10.last) ? 5'd4 : 5'd0) - (d_pop ? 5'd1 : 5'd0);
    if (d_pop) begin
      d_q <= d_q + 2'd1;
      if (d_q == 2'd3) d_s <= (d_s == 2'(rps - 3'd1)) ? 2'd0 : d_s + 2'd1;
    end
    if (!rst_n || start) begin
      d_cnt <= 5'd0;
      d_s   <= 2'd0;
      d_q   <= 2'd0;
    end
  end

  // ---- drain: 4 lanes in lockstep -> |acc| -> FP32 ------------------------------------------
  // (WP-2.2b timing: done-bank select register, |acc| in 2 x 52-bit carry-pipelined stages,
  // 4-stage normalize / round; latency 3 + 4)
  localparam int AH = ACC_W / 2;
  logic                 ca_v;
  logic [ACC_W-1:0]     ca_a [4];
  logic [5:0]           ca_tok;
  logic [24:0]          ca_row0;
  logic                 ca_proj;
  logic [3:0]           ca_mask;
  always_ff @(posedge clk) begin
    ca_v <= d_pop;
    for (int i = 0; i < 4; i++) ca_a[i] <= dbank[i][d_s][d_q];
    ca_tok  <= 6'({dmeta_tt[d_s], d_q});
    ca_row0 <= dmeta_row0[d_s];
    ca_proj <= dmeta_proj[d_s];
    for (int i = 0; i < 4; i++)
      ca_mask[i] <= (7'({dmeta_tt[d_s], d_q}) < n_tok) && ((dmeta_row0[d_s] + 25'(i)) < rows);
    if (!rst_n) ca_v <= 1'b0;
  end
  logic                 cb_v;
  logic [ACC_W-1:0]     cb_x [4];
  logic [AH-1:0]        cb_lo [4];
  logic                 cb_cy [4], cb_sg [4];
  logic [5:0]           cb_tok;
  logic [24:0]          cb_row0;
  logic                 cb_proj;
  logic [3:0]           cb_mask;
  always_ff @(posedge clk) begin
    cb_v <= ca_v;
    for (int i = 0; i < 4; i++) begin
      logic [ACC_W-1:0] x;
      logic [AH:0]      part;
      x = ca_a[i] ^ {ACC_W{ca_a[i][ACC_W-1]}};
      part = {1'b0, x[AH-1:0]} + {{AH{1'b0}}, ca_a[i][ACC_W-1]};
      cb_x[i]  <= x;
      cb_lo[i] <= part[AH-1:0];
      cb_cy[i] <= part[AH];
      cb_sg[i] <= ca_a[i][ACC_W-1];
    end
    cb_tok  <= ca_tok;
    cb_row0 <= ca_row0;
    cb_proj <= ca_proj;
    cb_mask <= ca_mask;
    if (!rst_n) cb_v <= 1'b0;
  end
  logic                 c_v;
  logic [ACC_W-1:0]     c_mag [4];
  logic                 c_sgn [4];
  logic [5:0]           c_tok;
  logic [24:0]          c_row0;
  logic                 c_proj;
  logic [3:0]           c_mask;
  always_ff @(posedge clk) begin
    c_v <= cb_v;
    for (int i = 0; i < 4; i++) begin
      c_sgn[i] <= cb_sg[i];
      c_mag[i] <= {cb_x[i][ACC_W-1:AH] + {{(ACC_W-AH-1){1'b0}}, cb_cy[i]}, cb_lo[i]};
    end
    c_tok  <= cb_tok;
    c_row0 <= cb_row0;
    c_proj <= cb_proj;
    c_mask <= cb_mask;
    if (!rst_n) c_v <= 1'b0;
  end

  logic [3:0] r_v;
  for (genvar i = 0; i < 4; i++) begin : g_cvt
    tf_fx_round_f32_p4 #(.W(ACC_W), .EW(14)) u_cvt (
      .clk(clk), .rst_n(rst_n), .in_valid(c_v), .mag(c_mag[i]), .sign(c_sgn[i]), .f0(-14'sd48),
      .sticky_in(1'b0), .force_en(1'b0), .force_val(32'd0), .out_valid(r_v[i]), .res(res_val[i])
    );
  end
  logic [5:0]  o_tok [4];
  logic [24:0] o_row0 [4];
  logic        o_proj [4];
  logic [3:0]  o_mask [4];
  always_ff @(posedge clk) begin
    o_tok[0]  <= c_tok;
    o_row0[0] <= c_row0;
    o_proj[0] <= c_proj;
    o_mask[0] <= c_mask;
    for (int k = 1; k < 4; k++) begin
      o_tok[k]  <= o_tok[k-1];
      o_row0[k] <= o_row0[k-1];
      o_proj[k] <= o_proj[k-1];
      o_mask[k] <= o_mask[k-1];
    end
  end
  assign res_valid = r_v[0];
  assign res_mask  = o_mask[3];
  assign res_tok   = o_tok[3];
  assign res_row0  = o_row0[3];
  assign res_proj  = o_proj[3];

  // ---- busy / done: sequencer finished and the pipeline drained ---------------------------
  localparam int PIPE = 20;
  logic [PIPE-1:0] act_hist;
  always_ff @(posedge clk) begin
    act_hist <= {act_hist[PIPE-2:0], (can_issue | m10.v | d_pop | ca_v | cb_v | c_v | r_v[0])};
    if (!rst_n) act_hist <= '0;
  end
  logic busy_q;
  always_ff @(posedge clk) begin
    done <= 1'b0;
    if (start) busy_q <= 1'b1;
    else if (busy_q && !run && (act_hist == '0) && !(mp_any | m3.v | m4.v | m5.v | m5b.v | m6.v | m6a.v | m7.v | m7b.v | m8.v | m8a.v | m9.v | m10.v)
             && d_cnt == 5'd0) begin
      busy_q <= 1'b0;
      done   <= 1'b1;
    end
    if (!rst_n) begin
      busy_q <= 1'b0;
      done   <= 1'b0;
    end
  end
  assign busy = busy_q;
endmodule

`default_nettype wire
