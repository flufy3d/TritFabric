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
  wire [31:0] need = bund_base + 32'(gw) + 32'(gsp);
  wire        can_issue = run && ($signed(avail - need) >= 0);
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
      rel       <= ring_base;
    end else if (can_issue) begin
      g <= g + 4'd1;
      if (g_last_grp) begin
        if (t_last) begin
          tt <= 4'd0;
          bn <= bn + 16'd1;
          bund_base <= bund_base + 32'd25;
          rel <= bund_base + 32'd25;               // whole bundle consumed by all tiles
          if (bn == n_bundles - 16'd1) run <= 1'b0;
        end else begin
          tt <= tt + 4'd1;
        end
      end
    end
    if (!rst_n) begin
      run <= 1'b0;
      rel <= 32'd0;
    end
  end

  assign win_req  = can_issue;
  assign win_base = bund_base + 32'(gw);
  assign act_re   = can_issue;
  assign act_addr = act_base + 9'(tt) * 9'(nb) + 9'(gcol);

  // metadata pipeline: issue (c0) -> window data (c2)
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
  meta_t m0, m1, m2;
  always_comb begin
    m0.v     = can_issue;
    m0.off8  = goff8;
    m0.first = (gcol == 4'd0);
    m0.last  = (gcol == 4'(nb - 5'd1));
    m0.slot  = gslot;
    m0.tt    = tt;
    m0.row0  = gu_mode ? 25'({bn[15:1], 2'b00}) : 25'(bn) * 25'(rpb) + 25'({gslot, 2'b00});
    m0.proj  = gu_mode & bn[0];
  end
  always_ff @(posedge clk) begin
    m1 <= m0;
    m2 <= m1;
    if (!rst_n) begin
      m1.v <= 1'b0;
      m2.v <= 1'b0;
    end
  end
  // activation lines arrive at c1: hold one cycle to meet the window at c2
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
            ps8[i][q][s][o] = '0;
            for (int l = 0; l < 8; l++) begin
              logic signed [7:0] y;
              logic [1:0] c;
              y = act4[q][8*(32*s + 8*o + l) +: 8];
              c = tc4[i][32*s + 8*o + l];
              if (c[0]) ps8[i][q][s][o] = c[1] ? ps8[i][q][s][o] - 12'(y) : ps8[i][q][s][o] + 12'(y);
            end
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

  logic signed [13:0] isum [4][4][4];
  always_comb begin
    for (int i = 0; i < 4; i++)
      for (int q = 0; q < 4; q++)
        for (int s = 0; s < 4; s++)
          isum[i][q][s] = 14'(ps5[i][q][s][0]) + 14'(ps5[i][q][s][1]) + 14'(ps5[i][q][s][2]) + 14'(ps5[i][q][s][3]);
  end
  meta_t              m6;
  logic signed [13:0] isum6 [4][4][4];
  logic [15:0]        dw6 [4];
  logic [168:0]       asc6 [4];
  always_ff @(posedge clk) begin
    m6    <= m5;
    isum6 <= isum;
    dw6   <= dw5;
    asc6  <= asc5;
    if (!rst_n) m6.v <= 1'b0;
  end

  // ---- c6: P_s = isum_s * A_s (DSP), c7: V = sum_s P_s ---------------------------------------
  logic signed [54:0] prod7 [4][4][4];
  meta_t              m7;
  logic [15:0]        dw7 [4];
  logic [4:0]         exlo7 [4];
  always_ff @(posedge clk) begin
    for (int i = 0; i < 4; i++)
      for (int q = 0; q < 4; q++)
        for (int s = 0; s < 4; s++)
          prod7[i][q][s] <= 55'(isum6[i][q][s]) * 55'($signed(asc6[q][41*s +: 41]));
    for (int q = 0; q < 4; q++) exlo7[q] <= asc6[q][164 +: 5];
    m7  <= m6;
    dw7 <= dw6;
    if (!rst_n) m7.v <= 1'b0;
  end
  logic signed [56:0] vsum8 [4][4];
  meta_t              m8;
  logic [15:0]        dw8 [4];
  logic [4:0]         exlo8 [4];
  always_ff @(posedge clk) begin
    for (int i = 0; i < 4; i++)
      for (int q = 0; q < 4; q++)
        vsum8[i][q] <= 57'(prod7[i][q][0]) + 57'(prod7[i][q][1]) + 57'(prod7[i][q][2]) + 57'(prod7[i][q][3]);
    m8    <= m7;
    dw8   <= dw7;
    exlo8 <= exlo7;
    if (!rst_n) m8.v <= 1'b0;
  end

  // ---- c8: W = V * sig(d_w) (signed), shift amount ------------------------------------------
  logic signed [68:0] w9 [4][4];
  logic [5:0]         sh9 [4][4];
  meta_t              m9;
  always_ff @(posedge clk) begin
    for (int i = 0; i < 4; i++) begin
      logic signed [12:0] sw;
      sw = dw8[i][15] ? -13'($signed({2'b00, f16_sig(dw8[i])})) : 13'($signed({2'b00, f16_sig(dw8[i])}));
      for (int q = 0; q < 4; q++) begin
        w9[i][q]  <= 69'(vsum8[i][q]) * 69'(sw);
        sh9[i][q] <= 6'(exlo8[q]) + 6'(f16_exp1(dw8[i])) - 6'd2;
      end
    end
    m9 <= m8;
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
  logic signed [ACC_W-1:0] acc  [4][4][4];   // [lane][tok][slot]
  logic signed [ACC_W-1:0] dbank[4][4][4];   // [lane][slot][tok]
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

  // ---- drain: 4 lanes in lockstep -> |acc| -> FP32 (latency 1 + 2) -------------------------
  logic                 c_v;
  logic [ACC_W-1:0]     c_mag [4];
  logic                 c_sgn [4];
  logic [5:0]           c_tok;
  logic [24:0]          c_row0;
  logic                 c_proj;
  logic [3:0]           c_mask;
  always_ff @(posedge clk) begin
    c_v <= d_pop;
    for (int i = 0; i < 4; i++) begin
      logic signed [ACC_W-1:0] a;
      a = dbank[i][d_s][d_q];
      c_sgn[i] <= a[ACC_W-1];
      c_mag[i] <= a[ACC_W-1] ? ACC_W'(-a) : ACC_W'(a);
    end
    c_tok  <= 6'({dmeta_tt[d_s], d_q});
    c_row0 <= dmeta_row0[d_s];
    c_proj <= dmeta_proj[d_s];
    for (int i = 0; i < 4; i++)
      c_mask[i] <= (7'({dmeta_tt[d_s], d_q}) < n_tok) && ((dmeta_row0[d_s] + 25'(i)) < rows);
    if (!rst_n) c_v <= 1'b0;
  end

  logic [3:0] r_v;
  for (genvar i = 0; i < 4; i++) begin : g_cvt
    tf_fx_round_f32 #(.W(ACC_W), .EW(14)) u_cvt (
      .clk(clk), .rst_n(rst_n), .in_valid(c_v), .mag(c_mag[i]), .sign(c_sgn[i]), .f0(-14'sd48),
      .sticky_in(1'b0), .force_en(1'b0), .force_val(32'd0), .out_valid(r_v[i]), .res(res_val[i])
    );
  end
  logic [5:0]  o_tok [2];
  logic [24:0] o_row0 [2];
  logic        o_proj [2];
  logic [3:0]  o_mask [2];
  always_ff @(posedge clk) begin
    o_tok[0]  <= c_tok;   o_tok[1]  <= o_tok[0];
    o_row0[0] <= c_row0;  o_row0[1] <= o_row0[0];
    o_proj[0] <= c_proj;  o_proj[1] <= o_proj[0];
    o_mask[0] <= c_mask;  o_mask[1] <= o_mask[0];
  end
  assign res_valid = r_v[0];
  assign res_mask  = o_mask[1];
  assign res_tok   = o_tok[1];
  assign res_row0  = o_row0[1];
  assign res_proj  = o_proj[1];

  // ---- busy / done: sequencer finished and the pipeline drained ---------------------------
  localparam int PIPE = 16;
  logic [PIPE-1:0] act_hist;
  always_ff @(posedge clk) begin
    act_hist <= {act_hist[PIPE-2:0], (can_issue | m10.v | d_pop | c_v | r_v[0])};
    if (!rst_n) act_hist <= '0;
  end
  logic busy_q;
  always_ff @(posedge clk) begin
    done <= 1'b0;
    if (start) busy_q <= 1'b1;
    else if (busy_q && !run && (act_hist == '0) && !(m1.v | m2.v | m3.v | m4.v | m5.v | m6.v | m7.v | m8.v | m9.v | m10.v)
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
