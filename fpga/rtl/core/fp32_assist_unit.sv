// TritFabric WP-2.2a - IEEE-754 binary32 assist arithmetic (pure synthesizable SystemVerilog).
//
// All units are round-to-nearest-even with full subnormal support (x86 SSE/AVX semantics with
// MXCSR default: no FTZ / DAZ), so the fused-FFN steps reproduce the M3 / ggml AVX2 code bit for
// bit. Nothing here uses shortreal / $bitstoshortreal: Quartus maps the 24x24 significand
// products to Arria 10 27x27 DSP blocks and the rest to ALMs; Questa simulates the same RTL.
//
//   tf_fx_round_f32  wide fixed-point magnitude * 2^f0 (+ sticky) -> binary32, RNE   (lat 2)
//   tf_fp32_add      a +/- b                                                         (lat 4)
//   tf_fp32_fma      a * b + c, single rounding (also mul: c = -0)                     (lat 5)
//   tf_fp32_div      a / b (restoring, 1 quotient bit per stage, 1 result / cycle)     (lat 30)
//   tf_silu_mul      h = ggml_v_silu(g) * u  (ggml_v_expf FMA polynomial, exact)       (lat 84)
//   tf_q8_0_quant    4-lane stream -> quantize_row_q8_0 blocks (AVX2 path, exact)
//   tf_topk_filter   NL running Top-32 lists of (value, index), value desc, ties -> lower index
//   fp32_assist_unit fused-FFN assist datapath: SwiGLU stream -> FWHT input (+ Top-K host)
//
// Conversions that need no pipelining (fp16 <-> fp32, bf16 -> fp32, RNE int8) are functions in
// tf_core_pkg; int32 -> fp32 is tf_fx_round_f32 with f0 = 0.

`default_nettype none

// -------------------------------------------------------------------------------------------
// Normalize + round a non-negative fixed-point magnitude: value = (mag + frac) * 2^f0 where
// 0 < frac < 1 iff sticky_in. Precondition: mag == 0 implies the result is exactly zero.
// -------------------------------------------------------------------------------------------
module tf_fx_round_f32 #(
  parameter int W  = 64,
  parameter int EW = 14
) (
  input  wire logic                 clk,
  input  wire logic                 rst_n,
  input  wire logic                 in_valid,
  input  wire logic [W-1:0]         mag,
  input  wire logic                 sign,
  input  wire logic signed [EW-1:0] f0,
  input  wire logic                 sticky_in,
  input  wire logic                 force_en,
  input  wire logic [31:0]          force_val,
  output logic                      out_valid,
  output logic [31:0]               res
);
  localparam int LW = $clog2(W + 26) + 1;

  // ---- stage A: leading-one, exponent, rounding position --------------------------------
  logic [LW-1:0]      lz;
  logic signed [17:0] L, En, lsb;
  always_comb begin
    lz = LW'(W);
    for (int i = 0; i < W; i++) if (mag[i]) lz = LW'(W - 1 - i);
    L  = 18'(W - 1) - 18'($signed({1'b0, lz}));
    En = 18'(f0) + L + 18'sd127;
    if (En >= 18'sd1) lsb = L - 18'sd23;
    else lsb = -18'sd149 - 18'(f0);
  end

  logic          a_v, a_sign, a_st, a_zero, a_force;
  logic [31:0]   a_fval;
  logic [W-1:0]  a_mag;
  logic signed [17:0] a_E, a_lsb;
  always_ff @(posedge clk) begin
    a_v     <= in_valid;
    a_mag   <= mag;
    a_sign  <= sign;
    a_st    <= sticky_in;
    a_zero  <= (mag == '0);
    a_force <= force_en;
    a_fval  <= force_val;
    a_E     <= (En >= 18'sd1) ? En : 18'sd0;
    a_lsb   <= lsb;
    if (!rst_n) a_v <= 1'b0;
  end

  // ---- stage B: extract 24-bit significand + guard + sticky, round, pack ----------------
  logic [W+24:0] ext;
  logic [W+24:0] shd;
  logic [23:0]   mant;
  logic          guard, st;
  logic [24:0]   m25;
  logic signed [17:0] s, Eo;
  logic [31:0]   pk;
  always_comb begin
    s = a_lsb + 18'sd24;                       // >= 1 by construction
    if (s > 18'(W + 25)) s = 18'(W + 25);
    ext   = {a_mag, 25'd0};
    shd   = ext >> s;
    mant  = shd[24:1];
    guard = shd[0];
    st    = a_st;
    for (int i = 0; i < W; i++) if ((18'(i) < a_lsb - 18'sd1) && a_mag[i]) st = 1'b1;
    m25 = {1'b0, mant} + {24'd0, (guard & (st | mant[0]))};
    if (a_E == 18'sd0) Eo = m25[23] ? 18'sd1 : 18'sd0;
    else if (m25[24]) Eo = a_E + 18'sd1;
    else Eo = a_E;
    if (a_zero) pk = {a_sign, 31'd0};
    else if (Eo >= 18'sd255) pk = {a_sign, 8'hFF, 23'd0};
    else if (m25[24]) pk = {a_sign, Eo[7:0], m25[23:1]};
    else pk = {a_sign, Eo[7:0], m25[22:0]};
  end

  always_ff @(posedge clk) begin
    out_valid <= a_v;
    res       <= a_force ? a_fval : pk;
    if (!rst_n) out_valid <= 1'b0;
  end
endmodule

// -------------------------------------------------------------------------------------------
// r = a + b (sub = 0) or a - b (sub = 1), RNE. Latency 4.
// -------------------------------------------------------------------------------------------
module tf_fp32_add (
  input  wire logic        clk,
  input  wire logic        rst_n,
  input  wire logic        in_valid,
  input  wire logic [31:0] a,
  input  wire logic [31:0] b,
  input  wire logic        sub,
  output logic             out_valid,
  output logic [31:0]      r
);
  import tf_core_pkg::*;
  // ---- S1: unpack, specials, order, align ---------------------------------------------------
  logic        sa, sb;
  logic [7:0]  ea, eb;
  logic [23:0] ma, mb;
  logic        a_nan, b_nan, a_inf, b_inf;
  logic        a_ge;
  logic        s_top, s_oth;
  logic [7:0]  e_top, e_oth;
  logic [23:0] m_top, m_oth;
  logic [8:0]  d;
  logic [26:0] o_ext, o_sh;
  logic        o_st;
  logic        f_en;
  logic [31:0] f_val;
  always_comb begin
    sa = a[31];
    sb = b[31] ^ sub;
    ea = f32_exp1(a);
    eb = f32_exp1(b);
    ma = f32_sig(a);
    mb = f32_sig(b);
    a_nan = (a[30:23] == 8'hFF) && (a[22:0] != 23'd0);
    b_nan = (b[30:23] == 8'hFF) && (b[22:0] != 23'd0);
    a_inf = (a[30:23] == 8'hFF) && (a[22:0] == 23'd0);
    b_inf = (b[30:23] == 8'hFF) && (b[22:0] == 23'd0);
    f_en  = a_nan | b_nan | a_inf | b_inf;
    if (a_nan) f_val = a | 32'h0040_0000;
    else if (b_nan) f_val = b | 32'h0040_0000;
    else if (a_inf && b_inf && (sa != sb)) f_val = 32'hFFC0_0000;
    else if (a_inf) f_val = a;
    else f_val = {sb, 8'hFF, 23'd0};
    a_ge  = {ea, ma} >= {eb, mb};
    s_top = a_ge ? sa : sb;
    s_oth = a_ge ? sb : sa;
    e_top = a_ge ? ea : eb;
    e_oth = a_ge ? eb : ea;
    m_top = a_ge ? ma : mb;
    m_oth = a_ge ? mb : ma;
    d     = {1'b0, e_top} - {1'b0, e_oth};
    o_ext = {m_oth, 3'b000};
    if (d >= 9'd27) begin
      o_sh = '0;
      o_st = (m_oth != 24'd0);
    end else begin
      o_sh = o_ext >> d;
      o_st = 1'b0;
      for (int i = 0; i < 27; i++) if ((9'(i) < d) && o_ext[i]) o_st = 1'b1;
    end
  end

  logic        s1_v, s1_stop, s1_sub, s1_st, s1_fen;
  logic [31:0] s1_fval;
  logic [27:0] s1_T, s1_O;
  logic signed [13:0] s1_f0;
  always_ff @(posedge clk) begin
    s1_v    <= in_valid;
    s1_stop <= s_top;
    s1_sub  <= s_top ^ s_oth;
    s1_T    <= {1'b0, m_top, 3'b000};
    s1_O    <= {1'b0, o_sh};
    s1_st   <= o_st;
    s1_f0   <= 14'($signed({6'd0, e_top})) - 14'sd153;
    s1_fen  <= f_en;
    s1_fval <= f_val;
    if (!rst_n) s1_v <= 1'b0;
  end

  // ---- S2: add / subtract with sticky -------------------------------------------------------
  logic [27:0] R;
  logic        rsign;
  always_comb begin
    if (s1_sub) R = s1_T - s1_O - {27'd0, s1_st};
    else R = s1_T + s1_O;
    rsign = s1_stop;
    if (R == 28'd0 && !s1_st) rsign = s1_sub ? 1'b0 : s1_stop;
  end

  logic        s2_v, s2_sign, s2_st, s2_fen;
  logic [31:0] s2_fval;
  logic [27:0] s2_R;
  logic signed [13:0] s2_f0;
  always_ff @(posedge clk) begin
    s2_v    <= s1_v;
    s2_R    <= R;
    s2_sign <= rsign;
    s2_st   <= s1_st;
    s2_f0   <= s1_f0;
    s2_fen  <= s1_fen;
    s2_fval <= s1_fval;
    if (!rst_n) s2_v <= 1'b0;
  end

  tf_fx_round_f32 #(.W(28), .EW(14)) u_rnd (
    .clk(clk), .rst_n(rst_n), .in_valid(s2_v), .mag(s2_R), .sign(s2_sign), .f0(s2_f0), .sticky_in(s2_st),
    .force_en(s2_fen), .force_val(s2_fval), .out_valid(out_valid), .res(r)
  );
endmodule

// -------------------------------------------------------------------------------------------
// r = a * b + c with a single rounding (vfmadd semantics). mul: pass c = 32'h8000_0000 (-0).
// Latency 5. The 24x24 product is the only DSP-mapped operation.
// -------------------------------------------------------------------------------------------
module tf_fp32_fma (
  input  wire logic        clk,
  input  wire logic        rst_n,
  input  wire logic        in_valid,
  input  wire logic [31:0] a,
  input  wire logic [31:0] b,
  input  wire logic [31:0] c,
  output logic             out_valid,
  output logic [31:0]      r
);
  import tf_core_pkg::*;
  // ---- S1: unpack, specials, significand product --------------------------------------------
  logic        a_nan, b_nan, c_nan, a_inf, b_inf, c_inf, a_zero, b_zero, c_zero;
  logic        sp;
  logic        f_en;
  logic [31:0] f_val;
  always_comb begin
    a_nan = (a[30:23] == 8'hFF) && (a[22:0] != 23'd0);
    b_nan = (b[30:23] == 8'hFF) && (b[22:0] != 23'd0);
    c_nan = (c[30:23] == 8'hFF) && (c[22:0] != 23'd0);
    a_inf = (a[30:23] == 8'hFF) && (a[22:0] == 23'd0);
    b_inf = (b[30:23] == 8'hFF) && (b[22:0] == 23'd0);
    c_inf = (c[30:23] == 8'hFF) && (c[22:0] == 23'd0);
    a_zero = (a[30:0] == 31'd0);
    b_zero = (b[30:0] == 31'd0);
    c_zero = (c[30:0] == 31'd0);
    sp = a[31] ^ b[31];
    f_en  = 1'b1;
    f_val = 32'd0;
    if (a_nan) f_val = a | 32'h0040_0000;
    else if (b_nan) f_val = b | 32'h0040_0000;
    else if (c_nan) f_val = c | 32'h0040_0000;
    else if ((a_inf && b_zero) || (b_inf && a_zero)) f_val = 32'hFFC0_0000;
    else if (a_inf || b_inf) f_val = (c_inf && (c[31] != sp)) ? 32'hFFC0_0000 : {sp, 8'hFF, 23'd0};
    else if (c_inf) f_val = c;
    else if (a_zero || b_zero) f_val = c_zero ? {sp & c[31], 31'd0} : c;
    else f_en = 1'b0;
  end

  logic        s1_v, s1_fen, s1_sp, s1_sc, s1_cz;
  logic [31:0] s1_fval;
  logic [47:0] s1_P;
  logic [23:0] s1_C;
  logic signed [11:0] s1_ep, s1_ec;
  always_ff @(posedge clk) begin
    s1_v    <= in_valid;
    s1_fen  <= f_en;
    s1_fval <= f_val;
    s1_sp   <= sp;
    s1_sc   <= c[31];
    s1_cz   <= c_zero;
    s1_P    <= f32_sig(a) * f32_sig(b);
    s1_C    <= f32_sig(c);
    s1_ep   <= 12'($signed({4'd0, f32_exp1(a)})) + 12'($signed({4'd0, f32_exp1(b)})) - 12'sd300;
    s1_ec   <= 12'($signed({4'd0, f32_exp1(c)})) - 12'sd150;
    if (!rst_n) s1_v <= 1'b0;
  end

  // ---- S2: align into a 77-bit frame (top operand MSB slot at bit 75, bit 76 = carry) --------
  logic               case_p;
  logic signed [12:0] pos;
  logic [47:0]        X;
  logic [76:0]        T, O;
  logic               ost;
  logic signed [13:0] f0;
  always_comb begin
    case_p = s1_cz || ((s1_ep + 12'sd48) >= (s1_ec + 12'sd24));
    if (case_p) begin
      T   = {1'b0, s1_P, 28'd0};
      f0  = 14'(s1_ep) - 14'sd28;
      pos = 13'(s1_ec) - 13'(s1_ep) + 13'sd28;
      X   = {24'd0, s1_C};
    end else begin
      T   = {1'b0, s1_C, 52'd0};
      f0  = 14'(s1_ec) - 14'sd52;
      pos = 13'(s1_ep) - 13'(s1_ec) + 13'sd52;
      X   = s1_P;
    end
    ost = 1'b0;
    if (pos >= 13'sd0) begin
      O = {29'd0, X} << pos;
    end else if (pos <= -13'sd48) begin
      O = '0;
      ost = (X != 48'd0);
    end else begin
      O = {29'd0, X >> (-pos)};
      for (int i = 0; i < 48; i++) if ((13'(i) < -pos) && X[i]) ost = 1'b1;
    end
  end

  logic        s2_v, s2_fen, s2_stop, s2_soth, s2_sub, s2_st;
  logic [31:0] s2_fval;
  logic [76:0] s2_T, s2_O;
  logic signed [13:0] s2_f0;
  always_ff @(posedge clk) begin
    s2_v    <= s1_v;
    s2_fen  <= s1_fen;
    s2_fval <= s1_fval;
    s2_T    <= T;
    s2_O    <= O;
    s2_st   <= ost;
    s2_f0   <= f0;
    s2_stop <= case_p ? s1_sp : s1_sc;
    s2_soth <= case_p ? s1_sc : s1_sp;
    s2_sub  <= s1_sp ^ s1_sc;
    if (!rst_n) s2_v <= 1'b0;
  end

  // ---- S3: add / subtract, magnitude ---------------------------------------------------------
  logic [77:0] Rs;
  logic [76:0] mag;
  logic        rsign;
  always_comb begin
    if (s2_sub) Rs = {1'b0, s2_T} - {1'b0, s2_O} - {77'd0, s2_st};
    else Rs = {1'b0, s2_T} + {1'b0, s2_O};
    if (Rs[77]) begin           // negative: only possible without sticky
      mag   = 77'(-Rs);
      rsign = s2_soth;
    end else begin
      mag   = Rs[76:0];
      rsign = s2_stop;
    end
    if (mag == 77'd0 && !s2_st) rsign = s2_sub ? 1'b0 : s2_stop;
  end

  logic        s3_v, s3_fen, s3_sign, s3_st;
  logic [31:0] s3_fval;
  logic [76:0] s3_mag;
  logic signed [13:0] s3_f0;
  always_ff @(posedge clk) begin
    s3_v    <= s2_v;
    s3_fen  <= s2_fen;
    s3_fval <= s2_fval;
    s3_mag  <= mag;
    s3_sign <= rsign;
    s3_st   <= s2_st;
    s3_f0   <= s2_f0;
    if (!rst_n) s3_v <= 1'b0;
  end

  tf_fx_round_f32 #(.W(77), .EW(14)) u_rnd (
    .clk(clk), .rst_n(rst_n), .in_valid(s3_v), .mag(s3_mag), .sign(s3_sign), .f0(s3_f0), .sticky_in(s3_st),
    .force_en(s3_fen), .force_val(s3_fval), .out_valid(out_valid), .res(r)
  );
endmodule

// -------------------------------------------------------------------------------------------
// r = a / b, RNE. Restoring division, one quotient bit per pipeline stage. Latency 30.
// -------------------------------------------------------------------------------------------
module tf_fp32_div (
  input  wire logic        clk,
  input  wire logic        rst_n,
  input  wire logic        in_valid,
  input  wire logic [31:0] a,
  input  wire logic [31:0] b,
  output logic             out_valid,
  output logic [31:0]      r
);
  import tf_core_pkg::*;
  localparam int QB = 27;
  // ---- S0: specials, pre-normalize subnormal significands ------------------------------------
  logic        a_nan, b_nan, a_inf, b_inf, a_zero, b_zero, s;
  logic        f_en;
  logic [31:0] f_val;
  logic [4:0]  lza, lzb;
  logic [23:0] sga, sgb;
  logic [23:0] na, nb;
  logic signed [11:0] f0;
  always_comb begin
    a_nan  = (a[30:23] == 8'hFF) && (a[22:0] != 23'd0);
    b_nan  = (b[30:23] == 8'hFF) && (b[22:0] != 23'd0);
    a_inf  = (a[30:23] == 8'hFF) && (a[22:0] == 23'd0);
    b_inf  = (b[30:23] == 8'hFF) && (b[22:0] == 23'd0);
    a_zero = (a[30:0] == 31'd0);
    b_zero = (b[30:0] == 31'd0);
    s      = a[31] ^ b[31];
    f_en   = 1'b1;
    f_val  = 32'd0;
    if (a_nan) f_val = a | 32'h0040_0000;
    else if (b_nan) f_val = b | 32'h0040_0000;
    else if ((a_inf && b_inf) || (a_zero && b_zero)) f_val = 32'hFFC0_0000;
    else if (a_inf || b_zero) f_val = {s, 8'hFF, 23'd0};
    else if (a_zero || b_inf) f_val = {s, 31'd0};
    else f_en = 1'b0;
    sga = f32_sig(a);
    sgb = f32_sig(b);
    lza = 5'd0;
    lzb = 5'd0;
    for (int i = 0; i < 24; i++) if (sga[i]) lza = 5'(23 - i);
    for (int i = 0; i < 24; i++) if (sgb[i]) lzb = 5'(23 - i);
    na = sga << lza;
    nb = sgb << lzb;
    // value = q * 2^((ea' - lza) - (eb' - lzb) - 26), q = floor(na * 2^26 / nb)
    f0 = 12'($signed({4'd0, f32_exp1(a)})) - 12'($signed({7'd0, lza}))
       - 12'($signed({4'd0, f32_exp1(b)})) + 12'($signed({7'd0, lzb})) - 12'sd26;
  end

  logic [24:0] st_r   [QB+1];
  logic [QB-1:0] st_q [QB+1];
  logic [23:0] st_d   [QB+1];
  logic        st_v   [QB+1];
  logic        st_s   [QB+1];
  logic        st_fen [QB+1];
  logic [31:0] st_fv  [QB+1];
  logic signed [11:0] st_f0 [QB+1];

  always_ff @(posedge clk) begin
    st_v[0]   <= in_valid;
    st_r[0]   <= {1'b0, na};
    st_q[0]   <= '0;
    st_d[0]   <= nb;
    st_s[0]   <= s;
    st_fen[0] <= f_en;
    st_fv[0]  <= f_val;
    st_f0[0]  <= f0;
    if (!rst_n) st_v[0] <= 1'b0;
  end

  for (genvar k = 0; k < QB; k++) begin : g_stage
    // stage k produces quotient bit (QB-1-k); stage 0 has no doubling
    logic [25:0] rr;
    logic        ge;
    always_comb begin
      rr = (k == 0) ? {1'b0, st_r[k]} : {st_r[k], 1'b0};
      ge = rr >= {2'b00, st_d[k]};
    end
    always_ff @(posedge clk) begin
      st_v[k+1]   <= st_v[k];
      st_r[k+1]   <= ge ? 25'(rr - {2'b00, st_d[k]}) : rr[24:0];
      st_q[k+1]   <= st_q[k] | (ge ? (QB'(1) << (QB - 1 - k)) : '0);
      st_d[k+1]   <= st_d[k];
      st_s[k+1]   <= st_s[k];
      st_fen[k+1] <= st_fen[k];
      st_fv[k+1]  <= st_fv[k];
      st_f0[k+1]  <= st_f0[k];
      if (!rst_n) st_v[k+1] <= 1'b0;
    end
  end

  tf_fx_round_f32 #(.W(QB), .EW(12)) u_rnd (
    .clk(clk), .rst_n(rst_n), .in_valid(st_v[QB]), .mag(st_q[QB]), .sign(st_s[QB]), .f0(st_f0[QB]),
    .sticky_in(st_r[QB] != 25'd0), .force_en(st_fen[QB]), .force_val(st_fv[QB]),
    .out_valid(out_valid), .res(r)
  );
endmodule

// -------------------------------------------------------------------------------------------
// Delay line helper for side-band data of the FP pipelines.
// -------------------------------------------------------------------------------------------
module tf_delay #(
  parameter int W = 32,
  parameter int N = 1
) (
  input  wire logic         clk,
  input  wire logic [W-1:0] d,
  output logic      [W-1:0] q
);
  if (N == 0) begin : g_wire
    assign q = d;
  end else begin : g_regs
    logic [W-1:0] s [N];
    always_ff @(posedge clk) begin
      s[0] <= d;
      for (int i = 1; i < N; i++) s[i] <= s[i-1];
    end
    assign q = s[N-1];
  end
endmodule

// Valid-bit delay line with synchronous reset.
module tf_delay_v #(
  parameter int N = 1
) (
  input  wire logic clk,
  input  wire logic rst_n,
  input  wire logic d,
  output logic      q
);
  logic [N-1:0] s;
  always_ff @(posedge clk) begin
    s <= {s[N-2 >= 0 ? N-2 : 0 : 0], d};
    if (!rst_n) s <= '0;
  end
  assign q = s[N-1];
endmodule

// -------------------------------------------------------------------------------------------
// h = ggml_v_silu(g) * u, exactly the AVX2 sequence of ggml_v_expf / ggml_v_silu (vec.h):
//   z = fma(-g, log2e, 0x1.8p23); n = z - 0x1.8p23; b = fnma(n, ln2lo, fnma(n, ln2hi, -g))
//   e = bits(z) << 23; k = e + bits(1.0); u2 = b*b
//   j = fma(fma(fma(c4, b, c3), u2, fma(c2, b, c1)), u2, c0*b)
//   exp = |n| <= 126 ? fma(k, j, k) : |n| > 192 ? s1*s1 : fma(s2, j, s2)*s1
//   silu = g / (1 + exp);  h = silu * u
// One element per cycle, latency 84.
// -------------------------------------------------------------------------------------------
module tf_silu_mul #(
  parameter int TW = 16          // side-band tag carried with each element
) (
  input  wire logic          clk,
  input  wire logic          rst_n,
  input  wire logic          in_valid,
  input  wire logic [31:0]   g,
  input  wire logic [31:0]   u,
  input  wire logic [TW-1:0] in_tag,
  output logic               out_valid,
  output logic [31:0]        h,
  output logic [TW-1:0]      out_tag
);
  localparam int LF = 5, LA = 4, LD = 30;
  localparam logic [31:0] R_MAGIC = 32'h4B40_0000;  // 0x1.8p23
  localparam logic [31:0] LOG2E   = 32'h3FB8_AA3B;  // 0x1.715476p+0
  localparam logic [31:0] LN2HI   = 32'h3F31_7200;  // 0x1.62e4p-1
  localparam logic [31:0] LN2LO   = 32'h35BF_BE8E;  // 0x1.7f7d1cp-20
  localparam logic [31:0] C4      = 32'h3C07_2010;  // 0x1.0e4020p-7
  localparam logic [31:0] C3      = 32'h3D2B_9F17;  // 0x1.573e2ep-5
  localparam logic [31:0] C2      = 32'h3E2A_AF33;  // 0x1.555e66p-3
  localparam logic [31:0] C1      = 32'h3EFF_FEDB;  // 0x1.fffdb6p-2
  localparam logic [31:0] C0      = 32'h3F7F_FFF6;  // 0x1.ffffecp-1
  localparam logic [31:0] ONE     = 32'h3F80_0000;
  localparam logic [31:0] NEG0    = 32'h8000_0000;
  localparam int T_N  = LF + LA;          // n ready
  localparam int T_B  = T_N + 2 * LF;     // b ready
  localparam int T_P  = T_B + LF;         // u2, p1, p2, p4 ready
  localparam int T_P3 = T_P + LF;         // p3 ready
  localparam int T_J  = T_P3 + LF;        // j ready
  localparam int T_F  = T_J + LF;         // f ready
  localparam int T_M  = T_F + LF;         // m ready
  localparam int T_D  = T_M + LA;         // den ready
  localparam int T_S  = T_D + LD;         // silu ready
  localparam int T_H  = T_S + LF;         // h ready

  logic [31:0] negx;
  assign negx = (g[30:0] == 31'd0) ? 32'd0 : (g ^ 32'h8000_0000);  // 0 - g

  // z = fma(-g, log2e, R)
  logic        z_v;
  logic [31:0] z;
  tf_fp32_fma u_z (.clk(clk), .rst_n(rst_n), .in_valid(in_valid), .a(negx), .b(LOG2E), .c(R_MAGIC), .out_valid(z_v), .r(z));
  // n = z - R
  logic        n_v;
  logic [31:0] n;
  tf_fp32_add u_n (.clk(clk), .rst_n(rst_n), .in_valid(z_v), .a(z), .b(R_MAGIC), .sub(1'b1), .out_valid(n_v), .r(n));
  logic [31:0] negx_n, z_n;
  tf_delay #(32, T_N) d_negx_n (.clk(clk), .d(negx), .q(negx_n));
  tf_delay #(32, LA) d_z_n (.clk(clk), .d(z), .q(z_n));
  // t1 = fnma(n, ln2hi, -g) = fma(-n, ln2hi, -g)
  logic        t1_v;
  logic [31:0] t1, n_t1;
  tf_fp32_fma u_t1 (.clk(clk), .rst_n(rst_n), .in_valid(n_v), .a(n ^ 32'h8000_0000), .b(LN2HI), .c(negx_n), .out_valid(t1_v), .r(t1));
  tf_delay #(32, LF) d_n_t1 (.clk(clk), .d(n), .q(n_t1));
  // b = fma(-n, ln2lo, t1)
  logic        b_v;
  logic [31:0] bb;
  tf_fp32_fma u_b (.clk(clk), .rst_n(rst_n), .in_valid(t1_v), .a(n_t1 ^ 32'h8000_0000), .b(LN2LO), .c(t1), .out_valid(b_v), .r(bb));
  // u2 = b*b, p1 = fma(c4, b, c3), p2 = fma(c2, b, c1), p4 = c0*b
  logic        p_v;
  logic [31:0] u2, p1, p2, p4;
  tf_fp32_fma u_u2 (.clk(clk), .rst_n(rst_n), .in_valid(b_v), .a(bb), .b(bb), .c(NEG0), .out_valid(p_v), .r(u2));
  tf_fp32_fma u_p1 (.clk(clk), .rst_n(rst_n), .in_valid(b_v), .a(C4), .b(bb), .c(C3), .out_valid(), .r(p1));
  tf_fp32_fma u_p2 (.clk(clk), .rst_n(rst_n), .in_valid(b_v), .a(C2), .b(bb), .c(C1), .out_valid(), .r(p2));
  tf_fp32_fma u_p4 (.clk(clk), .rst_n(rst_n), .in_valid(b_v), .a(C0), .b(bb), .c(NEG0), .out_valid(), .r(p4));
  // p3 = fma(p1, u2, p2)
  logic        p3_v;
  logic [31:0] p3, u2_d, p4_d;
  tf_fp32_fma u_p3 (.clk(clk), .rst_n(rst_n), .in_valid(p_v), .a(p1), .b(u2), .c(p2), .out_valid(p3_v), .r(p3));
  tf_delay #(32, LF) d_u2 (.clk(clk), .d(u2), .q(u2_d));
  tf_delay #(32, LF) d_p4 (.clk(clk), .d(p4), .q(p4_d));
  // j = fma(p3, u2, p4)
  logic        j_v;
  logic [31:0] j;
  tf_fp32_fma u_j (.clk(clk), .rst_n(rst_n), .in_valid(p3_v), .a(p3), .b(u2_d), .c(p4_d), .out_valid(j_v), .r(j));
  // range selection from z, n (delayed to T_J)
  logic [31:0] z_j, n_j;
  tf_delay #(32, T_J - T_N) d_z_j (.clk(clk), .d(z_n), .q(z_j));
  tf_delay #(32, T_J - T_N) d_n_j (.clk(clk), .d(n), .q(n_j));
  logic [31:0] e_j, k_j, s1_j, s2_j, gg_j;
  logic        c_j, dd_j;
  always_comb begin
    e_j  = z_j << 23;
    k_j  = e_j + ONE;
    c_j  = (n_j[30:0] > 31'h42FC_0000);              // |n| > 126
    dd_j = (n_j[30:0] > 31'h4340_0000);              // |n| > 192
    gg_j = (n_j[31] || n_j[30:0] == 31'd0) ? 32'h8200_0000 : 32'd0;   // n <= 0
    s1_j = gg_j + 32'h7F00_0000;
    s2_j = e_j - gg_j;
  end
  // f = fma(c ? s2 : k, j, c ? s2 : k)
  logic        f_v;
  logic [31:0] f, fk;
  assign fk = c_j ? s2_j : k_j;
  tf_fp32_fma u_f (.clk(clk), .rst_n(rst_n), .in_valid(j_v), .a(fk), .b(j), .c(fk), .out_valid(f_v), .r(f));
  logic [31:0] s1_f;
  logic        c_f, dd_f;
  tf_delay #(32, LF) d_s1_f (.clk(clk), .d(s1_j), .q(s1_f));
  tf_delay #(2, LF) d_cd_f (.clk(clk), .d({c_j, dd_j}), .q({c_f, dd_f}));
  // m = d ? s1*s1 : f*s1
  logic        m_v;
  logic [31:0] m, f_m;
  logic        c_m;
  tf_fp32_fma u_m (.clk(clk), .rst_n(rst_n), .in_valid(f_v), .a(dd_f ? s1_f : f), .b(s1_f), .c(NEG0), .out_valid(m_v), .r(m));
  tf_delay #(32, LF) d_f_m (.clk(clk), .d(f), .q(f_m));
  tf_delay #(1, LF) d_c_m (.clk(clk), .d(c_f), .q(c_m));
  // den = 1 + exp
  logic        den_v;
  logic [31:0] den;
  tf_fp32_add u_den (.clk(clk), .rst_n(rst_n), .in_valid(m_v), .a(ONE), .b(c_m ? m : f_m), .sub(1'b0), .out_valid(den_v), .r(den));
  // silu = g / den
  logic [31:0] g_d, u_s;
  tf_delay #(32, T_D) d_g (.clk(clk), .d(g), .q(g_d));
  logic        s_v;
  logic [31:0] silu;
  tf_fp32_div u_div (.clk(clk), .rst_n(rst_n), .in_valid(den_v), .a(g_d), .b(den), .out_valid(s_v), .r(silu));
  tf_delay #(32, T_S) d_u (.clk(clk), .d(u), .q(u_s));
  // h = silu * u
  tf_fp32_fma u_h (.clk(clk), .rst_n(rst_n), .in_valid(s_v), .a(silu), .b(u_s), .c(NEG0), .out_valid(out_valid), .r(h));
  tf_delay #(TW, T_H) d_tag (.clk(clk), .d(in_tag), .q(out_tag));
endmodule

// -------------------------------------------------------------------------------------------
// quantize_row_q8_0 (ggml-cpu x86 AVX2 branch) over a stream of 4 floats / cycle:
//   amax = max |x|; d = amax / 127.f -> fp16 (RNE); id = amax ? 127.f / amax : 0
//   q = sat8(rint(x * id))
// Blocks of 32 elements arrive in 8 consecutive valid beats. Output: one block (32 x int8 +
// fp16 d) per valid, in input order, with the block's tag.
// -------------------------------------------------------------------------------------------
module tf_q8_0_quant #(
  parameter int TW = 16
) (
  input  wire logic           clk,
  input  wire logic           rst_n,
  input  wire logic           in_valid,
  input  wire logic [127:0]   in_x,        // 4 x f32, element 4c+i at [32i +: 32]
  input  wire logic [TW-1:0]  in_tag,      // tag of the block (sampled on its first beat)
  output logic                out_valid,
  output logic [255:0]        out_qs,      // 32 x int8, element e at [8e +: 8]
  output logic [15:0]         out_d,       // fp16 scale
  output logic [TW-1:0]       out_tag
);
  import tf_core_pkg::*;
  localparam int LD = 30, LF = 5;
  localparam int NBLK = 8;                 // blocks in flight (>= LD/8 + 3)
  localparam logic [31:0] F127 = 32'h42FE_0000;

  // ---- block assembly + max |x| ---------------------------------------------------------------
  logic [2:0]    beat;
  logic [1023:0] blk;
  logic [30:0]   amax;
  logic [TW-1:0] tag_c;
  logic [30:0]   m4;
  always_comb begin
    m4 = amax;
    if (beat == 3'd0) m4 = 31'd0;
    for (int i = 0; i < 4; i++) if (in_x[32*i +: 31] > m4) m4 = in_x[32*i +: 31];
  end

  logic          done_v;
  logic [1023:0] done_blk;
  logic [30:0]   done_max;
  logic [TW-1:0] done_tag;
  always_ff @(posedge clk) begin
    done_v <= 1'b0;
    if (in_valid) begin
      blk[128*beat +: 128] <= in_x;
      amax <= m4;
      if (beat == 3'd0) tag_c <= in_tag;
      beat <= beat + 3'd1;
      if (beat == 3'd7) begin
        done_v   <= 1'b1;
        done_blk <= {in_x, blk[895:0]};
        done_max <= m4;
        done_tag <= (beat == 3'd0) ? in_tag : tag_c;
      end
    end
    if (!rst_n) beat <= 3'd0;
  end

  // ---- divider: d = amax/127 (cycle 0), id = 127/amax (cycle 1) -------------------------------
  logic        dv_sel;                     // 0: d, 1: id
  logic        dv_in;
  logic [31:0] dv_a, dv_b;
  logic [30:0] max_hold;
  logic        id_pend;
  always_ff @(posedge clk) begin
    id_pend <= done_v;
    if (done_v) max_hold <= done_max;
    if (!rst_n) id_pend <= 1'b0;
  end
  always_comb begin
    dv_in = done_v | id_pend;
    dv_a  = done_v ? {1'b0, done_max} : F127;
    dv_b  = done_v ? F127 : {1'b0, max_hold};
  end
  logic        dv_ov;
  logic [31:0] dv_r;
  tf_fp32_div u_div (.clk(clk), .rst_n(rst_n), .in_valid(dv_in), .a(dv_a), .b(dv_b), .out_valid(dv_ov), .r(dv_r));
  logic dv_is_id;
  tf_delay_v #(LD) d_isid (.clk(clk), .rst_n(rst_n), .d(id_pend), .q(dv_is_id));

  // ---- block FIFO (in order) ---------------------------------------------------------------
  logic [1023:0] bq_x   [NBLK];
  logic [30:0]   bq_max [NBLK];
  logic [TW-1:0] bq_tag [NBLK];
  logic [15:0]   bq_d   [NBLK];
  logic [31:0]   bq_id  [NBLK];
  logic [$clog2(NBLK)-1:0] bq_wp, bq_dp, bq_ip, bq_rp;
  logic [$clog2(NBLK):0]   bq_ready;      // blocks with id available
  logic          mul_busy;
  logic [2:0]    mul_beat;
  logic          mul_start, mul_last;
  logic [$clog2(NBLK):0]   bq_cnt;        // blocks stored (debug / overflow check)
  assign mul_last  = mul_busy && (mul_beat == 3'd7);
  assign mul_start = (!mul_busy || mul_last) && (bq_ready != '0);   // back-to-back: 8 cycles / block

  always_ff @(posedge clk) begin
    if (done_v) begin
      bq_x[bq_wp]   <= done_blk;
      bq_max[bq_wp] <= done_max;
      bq_tag[bq_wp] <= done_tag;
      bq_wp <= bq_wp + 1'b1;
    end
    if (dv_ov && !dv_is_id) begin
      bq_d[bq_dp] <= f32_to_f16_rne(dv_r);
      bq_dp <= bq_dp + 1'b1;
    end
    if (dv_ov && dv_is_id) begin
      bq_id[bq_ip] <= (bq_max[bq_ip] == 31'd0) ? 32'd0 : dv_r;
      bq_ip <= bq_ip + 1'b1;
    end
    bq_ready <= bq_ready + ((dv_ov && dv_is_id) ? 1'b1 : 1'b0) - (mul_start ? 1'b1 : 1'b0);
    bq_cnt   <= bq_cnt + (done_v ? 1'b1 : 1'b0) - (mul_last ? 1'b1 : 1'b0);
    if (mul_start) begin
      mul_busy <= 1'b1;
      mul_beat <= 3'd0;
    end else if (mul_busy) begin
      mul_beat <= mul_beat + 3'd1;
      if (mul_last) mul_busy <= 1'b0;
    end
    if (mul_last) bq_rp <= bq_rp + 1'b1;
    if (!rst_n) begin
      bq_wp <= '0; bq_dp <= '0; bq_ip <= '0; bq_rp <= '0;
      bq_ready <= '0;
      bq_cnt <= '0;
      mul_busy <= 1'b0;
      mul_beat <= 3'd0;
    end
  end
`ifndef SYNTHESIS
  always_ff @(posedge clk) if (rst_n && done_v && bq_cnt == NBLK[$clog2(NBLK):0] && !mul_last)
    $error("%m: block FIFO overflow");
`endif

  // ---- x * id, 4 lanes over 8 beats, RNE to int8 ---------------------------------------------
  logic [2:0]  mb;
  logic [31:0] mprod [4];
  logic        mprod_v;
  for (genvar i = 0; i < 4; i++) begin : g_mul
    tf_fp32_fma u_m (
      .clk(clk), .rst_n(rst_n), .in_valid(mul_busy), .a(bq_x[bq_rp][128*mul_beat + 32*i +: 32]), .b(bq_id[bq_rp]),
      .c(32'h8000_0000), .out_valid(), .r(mprod[i])
    );
  end
  tf_delay_v #(LF) d_mv (.clk(clk), .rst_n(rst_n), .d(mul_busy), .q(mprod_v));
  tf_delay #(3, LF) d_mb (.clk(clk), .d(mul_beat), .q(mb));
  logic [15:0]   d_hold;
  logic [TW-1:0] t_hold;
  logic [15:0]   d_o;
  logic [TW-1:0] t_o;
  always_ff @(posedge clk) if (mul_busy && mul_beat == 3'd0) begin
    d_hold <= bq_d[bq_rp];
    t_hold <= bq_tag[bq_rp];
  end
  tf_delay #(16, LF) d_dd (.clk(clk), .d(d_hold), .q(d_o));
  tf_delay #(TW, LF) d_tt (.clk(clk), .d(t_hold), .q(t_o));

  logic [255:0] qacc;
  always_ff @(posedge clk) begin
    out_valid <= 1'b0;
    if (mprod_v) begin
      for (int i = 0; i < 4; i++) qacc[32*mb + 8*i +: 8] <= f32_rne_int8(mprod[i]);
      if (mb == 3'd7) begin
        out_valid <= 1'b1;
        out_qs    <= qacc;
        for (int i = 0; i < 4; i++) out_qs[224 + 8*i +: 8] <= f32_rne_int8(mprod[i]);
        out_d     <= d_o;
        out_tag   <= t_o;
      end
    end
    if (!rst_n) out_valid <= 1'b0;
  end
endmodule

// -------------------------------------------------------------------------------------------
// NL running Top-KM lists. Order: value descending (fp32 total order, -0 == +0), ties -> lower
// index. One insertion per cycle (any list); the k-th best of a list is entry k-1.
// -------------------------------------------------------------------------------------------
module tf_topk_filter #(
  parameter int NL = 4,
  parameter int KM = 32
) (
  input  wire logic                    clk,
  input  wire logic                    rst_n,
  input  wire logic                    clear,
  input  wire logic                    ins_valid,
  input  wire logic [$clog2(NL)-1:0]   ins_list,
  input  wire logic [31:0]             ins_val,
  input  wire logic [31:0]             ins_idx,
  input  wire logic [$clog2(NL)-1:0]   rd_list,
  input  wire logic [$clog2(KM)-1:0]   rd_pos,
  output logic [31:0]                  rd_val,
  output logic [31:0]                  rd_idx,
  output logic                         rd_ok
);
  import tf_core_pkg::*;
  logic [31:0] key [NL][KM];
  logic [31:0] val [NL][KM];
  logic [31:0] idx [NL][KM];
  logic        ok  [NL][KM];

  logic [31:0] nkey;
  logic [KM-1:0] better, first;
  always_comb begin
    nkey = f32_order_key(ins_val);
    for (int i = 0; i < KM; i++)
      better[i] = !ok[ins_list][i] || (nkey > key[ins_list][i]) ||
                  ((nkey == key[ins_list][i]) && (ins_idx < idx[ins_list][i]));
    first = better & ~{better[KM-2:0], 1'b0};   // insertion point (list is sorted)
  end

  always_ff @(posedge clk) begin
    if (ins_valid) begin
      // entries at / below the insertion point shift down by one, the new pair lands at it
      for (int i = KM - 1; i >= 1; i--) begin
        if (better[i]) begin
          if (first[i]) begin
            key[ins_list][i] <= nkey;
            val[ins_list][i] <= ins_val;
            idx[ins_list][i] <= ins_idx;
            ok[ins_list][i]  <= 1'b1;
          end else begin
            key[ins_list][i] <= key[ins_list][i-1];
            val[ins_list][i] <= val[ins_list][i-1];
            idx[ins_list][i] <= idx[ins_list][i-1];
            ok[ins_list][i]  <= ok[ins_list][i-1];
          end
        end
      end
      if (better[0]) begin             // first[0] == better[0]
        key[ins_list][0] <= nkey;
        val[ins_list][0] <= ins_val;
        idx[ins_list][0] <= ins_idx;
        ok[ins_list][0]  <= 1'b1;
      end
    end
    if (clear || !rst_n)
      for (int l = 0; l < NL; l++) for (int i = 0; i < KM; i++) ok[l][i] <= 1'b0;
  end

  assign rd_val = val[rd_list][rd_pos];
  assign rd_idx = idx[rd_list][rd_pos];
  assign rd_ok  = ok[rd_list][rd_pos];
endmodule

// -------------------------------------------------------------------------------------------
// Fused-FFN / FWHT_IN assist datapath (one instance in tf_matrix_core):
//   x path : f32 input vectors (4 / cycle, from tf_act_loader)            -> FWHT-512 -> Q8_0
//   h path : (g, u) pairs (1 / cycle) -> h = silu(g) * u -> 4-lane gather -> FWHT-512 -> Q8_0
// Q8_0 blocks are packed 4 per activation line (128 x i8 + A_s + ex'_lo) and written to the
// activation banks at line_base + (t / 4) * lines_per_tok + block / 4, bank t % 4.
// Tags: {token[5:0], vector index within the token[9:0]} (x) / {token, element index} (h).
// -------------------------------------------------------------------------------------------
module fp32_assist_unit (
  input  wire logic          clk,
  input  wire logic          rst_n,
  input  wire logic          src_h,          // FWHT input: 0 = x stream, 1 = SwiGLU output
  input  wire logic [8:0]    line_base,
  input  wire logic [8:0]    lines_per_tok,  // K / 128 of the transformed vector
  // x stream
  input  wire logic          fx_valid,
  input  wire logic [127:0]  fx_data,
  input  wire logic [15:0]   fx_tag,
  // SwiGLU element stream
  input  wire logic          sg_valid,
  input  wire logic [31:0]   sg_g,
  input  wire logic [31:0]   sg_u,
  input  wire logic [15:0]   sg_tag,         // {token, element index}
  // activation line writes
  output logic               lw_valid,
  output logic [1:0]         lw_bank,
  output logic [8:0]         lw_addr,
  output logic [1199:0]      lw_data
);
  import tf_core_pkg::*;

  // ---- SwiGLU, then gather 4 consecutive elements into one FWHT vector ----------------------
  logic        h_v;
  logic [31:0] h_x;
  logic [15:0] h_tag;
  tf_silu_mul #(.TW(16)) u_silu (
    .clk(clk), .rst_n(rst_n), .in_valid(sg_valid), .g(sg_g), .u(sg_u), .in_tag(sg_tag),
    .out_valid(h_v), .h(h_x), .out_tag(h_tag)
  );
  logic         hv_v;
  logic [127:0] hv_x;
  logic [15:0]  hv_tag;
  logic [95:0]  hg;
  always_ff @(posedge clk) begin
    hv_v <= 1'b0;
    if (h_v) begin
      case (h_tag[1:0])
        2'd0: hg[31:0]  <= h_x;
        2'd1: hg[63:32] <= h_x;
        2'd2: hg[95:64] <= h_x;
        default: begin
          hv_v   <= 1'b1;
          hv_x   <= {h_x, hg};
          hv_tag <= {h_tag[15:10], 2'b00, h_tag[9:2]};      // {token, vector index}
        end
      endcase
    end
    if (!rst_n) hv_v <= 1'b0;
  end

  // ---- FWHT-512 + Q8_0 -------------------------------------------------------------------------
  logic         fw_v;
  logic [127:0] fw_x;
  logic [15:0]  fw_tag;
  fwht512_unit #(.LANES(4), .TW(16)) u_fwht (
    .clk(clk), .rst_n(rst_n),
    .in_valid(src_h ? hv_v : fx_valid), .in_x(src_h ? hv_x : fx_data), .in_tag(src_h ? hv_tag : fx_tag),
    .out_valid(fw_v), .out_x(fw_x), .out_tag(fw_tag)
  );
  logic         qb_v;
  logic [255:0] qb_qs;
  logic [15:0]  qb_d, qb_tag;
  tf_q8_0_quant #(.TW(16)) u_q80 (
    .clk(clk), .rst_n(rst_n), .in_valid(fw_v), .in_x(fw_x), .in_tag(fw_tag),
    .out_valid(qb_v), .out_qs(qb_qs), .out_d(qb_d), .out_tag(qb_tag)
  );

  // ---- line packer: 4 consecutive Q8_0 blocks -> one activation line ------------------------
  logic [767:0] pq;
  logic [47:0]  pd;
  always_ff @(posedge clk) begin
    lw_valid <= 1'b0;
    if (qb_v) begin
      // block index within the token = vector index / 8
      logic [6:0] bidx;
      bidx = qb_tag[9:3];
      case (bidx[1:0])
        2'd0: begin pq[255:0]   <= qb_qs; pd[15:0]  <= qb_d; end
        2'd1: begin pq[511:256] <= qb_qs; pd[31:16] <= qb_d; end
        2'd2: begin pq[767:512] <= qb_qs; pd[47:32] <= qb_d; end
        default: begin
          lw_valid <= 1'b1;
          lw_bank  <= qb_tag[11:10];
          lw_addr  <= line_base + 9'(qb_tag[15:12]) * lines_per_tok + 9'(bidx[6:2]);
          lw_data  <= {7'd0, q80_line_scales({qb_d, pd}), qb_qs, pq};
        end
      endcase
    end
    if (!rst_n) lw_valid <= 1'b0;
  end
endmodule

`default_nettype wire
