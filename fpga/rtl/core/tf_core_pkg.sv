// TritFabric WP-2.2a - shared parameters, layouts and combinational helpers of the matrix core.
//
// Everything here is synthesizable SystemVerilog-2012 (constant-bound loops only). The frozen
// host <-> FPGA ABI lives in fpga/rtl/tf_abi_pkg.sv; this package only adds the core-internal
// geometry (activation line layouts, ring / window sizes) and bit-exact numeric helpers.
//
// Numeric contract of the core (see fpga/rtl/core/README.md):
//   * every integer sub-block dot product is exact (PTQ1_0 x Q8_0, Q4_K / Q6_K x Q8_K);
//   * every row result is the exactly accumulated sum of exact (or 2^-40-truncated BF16 / F32
//     group) terms, rounded ONCE to FP32 (RNE) -> the WP-2.1 `out_exact` DSP model;
//   * the fused-FFN FP32 steps (FWHT-512, quantize_row_q8_0, ggml_v_silu) are IEEE-754 binary32
//     replicas of the M3 / ggml AVX2 code: same operations, same order, RNE, subnormals kept.
`ifndef TF_CORE_PKG_SV
`define TF_CORE_PKG_SV

package tf_core_pkg;

  // ---- core geometry ---------------------------------------------------------------------------
  localparam int B_TILE      = 4;      // token lanes of the integer engines (PTQ1, Q4_K, Q6_K)
  localparam int ACT_BANKS   = B_TILE; // activation banks: token t lives in bank t % 4
  localparam int ACT_LW      = 1200;   // activation line width (30 x 40-bit M20K slices)
  localparam int ACT_DEPTH   = 512;    // lines per bank
  localparam int ACT_AW      = 9;
  localparam int RING_WORDS  = 2048;   // per-channel dual-clock ring (4 banks x 512 x 576 b)
  localparam int RING_AW     = 11;
  localparam int WIN_WORDS   = 4;      // window read: 4 consecutive DDR words per core cycle
  localparam int WORD_W      = 576;
  localparam int WIN_W       = WIN_WORDS * WORD_W;  // 2304
  localparam int OUT_WORDS_CH = 32768; // per-channel result RAM (32-bit words)
  localparam int OUT_AW      = 15;

  // ---- FP32 assist unit latencies (in_valid -> out_valid, fully pipelined; WP-2.2b: deeper
  // pipelines for the 200 MHz core clock; every user schedule is derived from these) ---------------
  localparam int FP_LAT_ADD  = 8;      // tf_fp32_add
  localparam int FP_LAT_FMA  = 10;     // tf_fp32_fma
  localparam int FP_LAT_DIV  = 33;     // tf_fp32_div
  // Hop registers between the big blocks (WP-2.2b timing closure, tf_pipe): the engines, the ring
  // and the activation banks each fill a large part of the device, so every request / data /
  // command bus between them gets register stages with no logic in between.
  //   window:     engine win_req (c0) -> HOP_WREQ -> ring (address, output register, rotation = 3)
  //               -> HOP_WDAT -> engine win_data at c0 + WIN_LAT
  //   activation: engine act_re (c0) -> HOP_AREQ -> bank (address, output register = 2) -> HOP_ADAT
  //               -> engine act_rdata at c0 + WIN_LAT - 1 (the engines register it once more)
  localparam int HOP_CMD     = 2;      // engine command (start + quasi-static configuration)
  localparam int HOP_WREQ    = 2;      // engine register, core mux register
  localparam int HOP_WDAT    = 2;
  localparam int WIN_LAT     = HOP_WREQ + 3 + HOP_WDAT;                 // 7
  localparam int HOP_ADAT    = 1;
  localparam int HOP_AREQ    = WIN_LAT - 1 - 2 - HOP_ADAT;              // 3
  localparam int HOP_RES     = 1;      // engine results -> result RAM / Top-K routing
  localparam int HOP_RST     = 2;      // local reset copies
  localparam int MAX_B       = 64;
  localparam int MAX_TOPK    = 32;

  // ---- activation line layouts (ACT_LW bits) ----------------------------------------------------
  // Q8_0 line  (PTQ1 column j of token t): [8e+7:8e] = qs[128j + e] (e < 128);
  //            A_s at [1024+41s +: 41] = signed( sig(d_s) << (ex'_s - ex'_lo) ), s < 4;
  //            ex'_lo at [1188 +: 5]  (ex' = max(fp16 exponent field, 1)).
  localparam int Q80_A_LSB   = 1024;
  localparam int Q80_A_W     = 41;
  localparam int Q80_EXLO    = 1188;
  // Q8_K half line (token t, block b, half h): [1023:0] = qs[128h + e]; [1055:1024] = d (f32);
  //            [1056+16k +: 16] = bsums[8h + k] (k < 8).
  localparam int Q8K_D_LSB   = 1024;
  localparam int Q8K_BS_LSB  = 1056;
  // BF16_RAW line p: 72 bf16 (elements 72p .. 72p+71); FOR32 line p: 64 bf16; F32 line p: 36 f32.

  // ---- small helpers --------------------------------------------------------------------------
  function automatic int unsigned clog2u(input int unsigned v);
    int unsigned r;
    r = 0;
    while ((1 << r) < v) r++;
    return r;
  endfunction

  // fp16 fields: value = sig * 2^(ex' - 25), sig = {E != 0, M}, ex' = max(E, 1).
  function automatic logic [10:0] f16_sig(input logic [15:0] h);
    return {(h[14:10] != 5'd0), h[9:0]};
  endfunction
  function automatic logic [4:0] f16_exp1(input logic [15:0] h);
    return (h[14:10] == 5'd0) ? 5'd1 : h[14:10];
  endfunction

  // f32 fields: value = sig * 2^(E' - 150), sig = {E != 0, M} (24 b), E' = max(E, 1).
  function automatic logic [23:0] f32_sig(input logic [31:0] f);
    return {(f[30:23] != 8'd0), f[22:0]};
  endfunction
  function automatic logic [7:0] f32_exp1(input logic [31:0] f);
    return (f[30:23] == 8'd0) ? 8'd1 : f[30:23];
  endfunction

  // bf16 fields: value = sig * 2^(E' - 134), sig = {E != 0, M} (8 b).
  function automatic logic [7:0] bf16_sig(input logic [15:0] b);
    return {(b[14:7] != 8'd0), b[6:0]};
  endfunction
  function automatic logic [7:0] bf16_exp1(input logic [15:0] b);
    return (b[14:7] == 8'd0) ? 8'd1 : b[14:7];
  endfunction

  // fp16 -> fp32, exact (F16C semantics: subnormals normalized, NaN quieted).
  function automatic logic [31:0] f16_to_f32(input logic [15:0] h);
    logic [4:0]  e;
    logic [9:0]  m;
    logic [9:0]  mm;
    logic [7:0]  ee;
    int          k;
    e = h[14:10];
    m = h[9:0];
    if (e == 5'd31) return {h[15], 8'hFF, (m != 10'd0) ? {1'b1, m[8:0], 13'd0} : 23'd0};
    if (e != 5'd0) return {h[15], 8'(e) + 8'd112, m, 13'd0};
    if (m == 10'd0) return {h[15], 31'd0};
    // subnormal: value = m * 2^-24 -> normalize
    k = 0;
    for (int i = 9; i >= 0; i--) if (m[i] && k == 0) k = 10 - i;  // leading zeros + 1
    mm = m << k;
    ee = 8'd113 - 8'(k);
    return {h[15], ee, mm, 13'd0};
  endfunction

  // fp32 -> fp16 round-to-nearest-even (F16C _cvtss_sh(x, 0)).
  function automatic logic [15:0] f32_to_f16_rne(input logic [31:0] f);
    logic        s;
    logic [7:0]  e;
    logic [22:0] m;
    logic [23:0] sig;
    int          ue;        // unbiased exponent of the leading bit
    int          sh;        // right shift of sig to the fp16 LSB
    logic [24:0] t;
    logic [10:0] q;
    logic        g, st;
    logic [11:0] r;
    s = f[31];
    e = f[30:23];
    m = f[22:0];
    if (e == 8'hFF) return (m != 23'd0) ? {s, 5'h1F, 1'b1, m[21:13]} : {s, 5'h1F, 10'd0};
    if (e == 8'd0) return {s, 15'd0};  // fp32 subnormals are far below the fp16 range
    sig = {1'b1, m};
    ue  = int'(e) - 127;
    if (ue > 15) return {s, 5'h1F, 10'd0};
    // fp16 normal: LSB weight 2^(ue-10); subnormal: LSB weight 2^-24
    if (ue >= -14) sh = 13;
    else sh = 13 + (-14 - ue);
    if (sh > 24) return {s, 15'd0};  // < 2^-25: rounds to zero (ties impossible: sig >= 2^23)
    t  = {1'b0, sig} >> sh;
    q  = t[10:0];
    g  = (sh >= 1) ? sig[sh-1] : 1'b0;
    st = 1'b0;
    for (int i = 0; i < 24; i++) if (i < sh - 1 && sig[i]) st = 1'b1;
    r = {1'b0, q} + {11'd0, (g & (st | q[0]))};
    if (ue >= -14) begin
      // normal (q has the hidden bit at [10])
      if (r[11]) begin
        if (ue + 1 > 15) return {s, 5'h1F, 10'd0};
        return {s, 5'(ue + 1 + 15), 10'd0};
      end
      return {s, 5'(ue + 15), r[9:0]};
    end
    // subnormal: r <= 0x400 -> exponent 1 when it rounds up to the min normal
    return {s, (r[10] ? 5'd1 : 5'd0), r[9:0]};
  endfunction

  // fp32 -> nearest-even integer, then int8 saturation (round_ps(NEAREST) + cvtps + packs).
  function automatic logic signed [7:0] f32_rne_int8(input logic [31:0] f);
    logic        s;
    logic [7:0]  e;
    logic [23:0] sig;
    int          sh;
    logic [23:0] ip;
    logic        g, st;
    int          v;
    s   = f[31];
    e   = f[30:23];
    sig = {1'b1, f[22:0]};
    if (e >= 8'd158) return -8'sd128;                // NaN / inf / |x| >= 2^31: 0x80000000 -> packs
    if (e < 8'd126) return 8'sd0;                    // |x| < 0.5
    if (e > 8'd133) return s ? -8'sd128 : 8'sd127;   // 256 <= |x| < 2^31: packs saturation
    sh = 150 - int'(e);                               // 17 .. 24 (value = sig >> sh)
    ip = sig >> sh;
    g  = sig[sh-1];
    st = 1'b0;
    for (int i = 0; i < 23; i++) if (i < sh - 1 && sig[i]) st = 1'b1;
    v = int'(ip) + ((g && (st || ip[0])) ? 1 : 0);
    if (s) v = -v;
    if (v > 127) return 8'sd127;
    if (v < -128) return -8'sd128;
    return 8'(v);
  endfunction

  // ---- the two conversions above split into 2 register stages with narrow arithmetic
  // (WP-2.2b timing): f(x) == *_b(*_a(x)) for every x (fpga/sim tb_fx_round_p4) -------------------
  typedef struct packed {
    logic [1:0] cls;      // 0 rounded, 1 zero, 2 -128 (NaN / inf / >= 2^31), 3 saturated
    logic       s;
    logic [6:0] ip;       // integer part (|x| < 256)
    logic       g, st;    // guard, sticky
  } i8a_t;
  function automatic i8a_t f32_rne_int8_a(input logic [31:0] f);
    i8a_t        r;
    logic [7:0]  e;
    logic [23:0] sig;
    logic [2:0]  k;       // 133 - e: value = sig >> (17 + k)
    e   = f[30:23];
    sig = {1'b1, f[22:0]};
    r   = '0;
    r.s = f[31];
    if (e >= 8'd158) r.cls = 2'd2;
    else if (e < 8'd126) r.cls = 2'd1;
    else if (e > 8'd133) r.cls = 2'd3;
    else begin
      k = 3'(8'd133 - e);
      for (int j = 0; j < 8; j++) if (k == 3'(j)) begin
        r.ip = 7'(sig >> (17 + j));
        r.g  = sig[16 + j];
        r.st = |(sig & ((24'd1 << (16 + j)) - 24'd1));
      end
    end
    return r;
  endfunction
  function automatic logic signed [7:0] f32_rne_int8_b(input i8a_t a);
    logic [7:0] v;
    case (a.cls)
      2'd1:    return 8'sd0;
      2'd2:    return -8'sd128;
      2'd3:    return a.s ? -8'sd128 : 8'sd127;
      default: begin
        v = {1'b0, a.ip} + {7'd0, (a.g & (a.st | a.ip[0]))};     // 0 .. 128
        if (a.s) return 8'(-v);
        return (v[7]) ? 8'sd127 : 8'(v);
      end
    endcase
  endfunction

  typedef struct packed {
    logic [1:0]  cls;     // 0 fp16 normal, 1 fp16 subnormal, 2 direct (r16)
    logic        s;
    logic [7:0]  e;
    logic [10:0] q;       // significand bits kept (normal: with the hidden bit)
    logic        g, st;   // guard, sticky
    logic [15:0] r16;     // direct result (NaN / inf / zero / overflow / underflow)
  } h16a_t;
  function automatic h16a_t f32_to_f16_rne_a(input logic [31:0] f);
    h16a_t       r;
    logic [7:0]  e;
    logic [22:0] m;
    logic [23:0] sig;
    logic [3:0]  k;       // subnormal: 112 - e, value = sig >> (14 + k)
    e   = f[30:23];
    m   = f[22:0];
    sig = {1'b1, m};
    r   = '0;
    r.s = f[31];
    r.e = e;
    if (e == 8'hFF) begin
      r.cls = 2'd2;
      r.r16 = (m != 23'd0) ? {f[31], 5'h1F, 1'b1, m[21:13]} : {f[31], 5'h1F, 10'd0};
    end else if (e == 8'd0) begin
      r.cls = 2'd2;
      r.r16 = {f[31], 15'd0};
    end else if (e > 8'd142) begin
      r.cls = 2'd2;
      r.r16 = {f[31], 5'h1F, 10'd0};
    end else if (e >= 8'd113) begin
      r.cls = 2'd0;
      r.q   = sig[23:13];
      r.g   = sig[12];
      r.st  = |sig[11:0];
    end else if (e < 8'd102) begin
      r.cls = 2'd2;
      r.r16 = {f[31], 15'd0};
    end else begin
      r.cls = 2'd1;
      k = 4'(8'd112 - e);
      for (int j = 0; j < 11; j++) if (k == 4'(j)) begin
        r.q  = 11'(sig >> (14 + j));
        r.g  = sig[13 + j];
        r.st = |(sig & ((24'd1 << (13 + j)) - 24'd1));
      end
    end
    return r;
  endfunction
  function automatic logic [15:0] f32_to_f16_rne_b(input h16a_t a);
    logic [11:0] r;
    r = {1'b0, a.q} + {11'd0, (a.g & (a.st | a.q[0]))};
    case (a.cls)
      2'd0: begin
        if (r[11]) return (a.e > 8'd141) ? {a.s, 5'h1F, 10'd0} : {a.s, 5'(a.e - 8'd111), 10'd0};
        return {a.s, 5'(a.e - 8'd112), r[9:0]};
      end
      2'd1:    return {a.s, (r[10] ? 5'd1 : 5'd0), r[9:0]};
      default: return a.r16;
    endcase
  endfunction

  // Total order key of a non-NaN fp32 for "descending, -0 == +0" comparisons (unsigned compare).
  function automatic logic [31:0] f32_order_key(input logic [31:0] f);
    logic [31:0] c;
    c = (f[30:0] == 31'd0) ? 32'd0 : f;  // canonical +0
    return c[31] ? ~c : (c | 32'h8000_0000);
  endfunction

  // PTQ1_0 trit of byte q at base-3 position n: {neg, nz}; value = nz ? (neg ? -1 : +1) : 0.
  // trit = ((uint8(q * 3^n) * 3) >> 8) - 1  (dequant_row_ptq1_0 / ptq1_trits).
  function automatic logic [1:0] ptq1_trit(input logic [7:0] q, input int n);
    logic [7:0] v;
    // constant multiplies mod 256 as shift-adds (kept in LUTs, never DSP blocks)
    case (n)
      0: v = q;
      1: v = (q << 1) + q;                              // * 3
      2: v = (q << 3) + q;                              // * 9
      3: v = (q << 4) + (q << 3) + (q << 1) + q;        // * 27
      default: v = (q << 6) + (q << 4) + q;             // * 81
    endcase
    if (v <= 8'd85) return 2'b11;       // -1
    if (v <= 8'd170) return 2'b00;      //  0
    return 2'b01;                       // +1
  endfunction

  // Element e (0..127) of a PTQ1_0 block -> (byte index in qs|qh, base-3 position).
  function automatic int ptq1_elem_byte(input int e);
    if (e < 80) return e % 16;
    if (e < 120) return 16 + (e - 80) % 8;
    return 24 + (e - 120) % 2;
  endfunction
  function automatic int ptq1_elem_pow(input int e);
    if (e < 80) return e / 16;
    if (e < 120) return (e - 80) / 8;
    return (e - 120) / 2;
  endfunction

  // Scale fields of a Q8_0 activation line from its 4 fp16 block scales (d0 in [15:0]):
  // [41s +: 41] = signed(sig_s << (ex'_s - ex'_lo)), [164 +: 5] = ex'_lo.
  function automatic logic [168:0] q80_line_scales(input logic [63:0] d16);
    logic [4:0]  ex [4];
    logic [4:0]  lo;
    logic [40:0] a;
    logic [168:0] r;
    for (int s = 0; s < 4; s++) ex[s] = f16_exp1(d16[16*s +: 16]);
    lo = ex[0];
    for (int s = 1; s < 4; s++) if (ex[s] < lo) lo = ex[s];
    r = '0;
    for (int s = 0; s < 4; s++) begin
      a = 41'(f16_sig(d16[16*s +: 16])) << (ex[s] - lo);
      r[41*s +: 41] = d16[16*s + 15] ? -a : a;
    end
    r[164 +: 5] = lo;
    return r;
  endfunction

  // Gray code (CDC of free-running word pointers)
  function automatic logic [31:0] bin2gray(input logic [31:0] b);
    return b ^ (b >> 1);
  endfunction
  function automatic logic [31:0] gray2bin(input logic [31:0] g);
    logic [31:0] b;
    b[31] = g[31];
    for (int i = 30; i >= 0; i--) b[i] = b[i+1] ^ g[i];
    return b;
  endfunction

  // Q4_K 6-bit scale / min of sub-block j (get_scale_min_k4).
  function automatic logic [11:0] q4k_scale_min(input logic [95:0] sc, input int j);
    logic [7:0] q [12];
    logic [5:0] d, mn;
    for (int i = 0; i < 12; i++) q[i] = sc[8*i +: 8];
    if (j < 4) begin
      d  = q[j][5:0];
      mn = q[j+4][5:0];
    end else begin
      d  = {q[j-4][7:6], q[j+4][3:0]};
      mn = {q[j][7:6], q[j+4][7:4]};
    end
    return {mn, d};
  endfunction

endpackage : tf_core_pkg

`endif  // TF_CORE_PKG_SV
