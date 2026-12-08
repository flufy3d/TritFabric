// TritFabric WP-2.2a - activation loader: 256-bit DMA beat stream (wire format of
// fpga/spec section 3.4, B rows back to back) -> engine-native activation lines.
//
// Wire units -> lines (ACT_LW = 1200 b, token t in bank t % 4, line = base + (t/4) * LPT + n):
//   Q8_0  (PTQ1)       136 B = 4 block_q8_0       -> 1 line: 128 x i8 + A_s + ex'_lo (q80_line_scales)
//   Q8_K  (Q4_K/Q6_K)  292 B = 1 block_q8_K       -> 2 half lines: 128 x i8 + d + 8 bsums
//   BF16  (BF16_RAW)   144 B = 72 bf16 (2 words)  -> 1 line
//   BF16  (FOR32)      128 B = 64 bf16 (2 blocks) -> 1 line
//   F32   (router)     144 B = 36 f32  (2 words)  -> 1 line
//   F32 + FWHT_IN      8 f32 / beat -> 2 x 4-lane vectors to the FWHT-512 assist (no lines)
// Every row is 32-byte aligned (validated by the core: RB % 32 == 0), so a unit completing in
// the newest beat sits at one of <= 8 statically known byte offsets of an 11-beat shift
// register: per-format extraction is a small mux, never a barrel shifter. A row's last unit may
// be short: it is extracted at its "virtual" end (bytes past the row end masked to zero; zero
// beats are injected after the final beat if needed). Per-token exponent anchors (Q8_K: max
// biased exponent of d; BF16 / F32: max over the row's elements) go to the em_* port.
// lmode, K, n_tok and lpt are quasi-static: the core sets them in its decode states, at least
// 3 cycles before start (row bytes and B * row bytes are registered from them, no dividers:
// units per row of the BF16 / F32 formats = lpt, e.g. ceil(2K / 144) = ceil(K / 72)).

`default_nettype none

module tf_act_loader (
  input  wire logic           clk,
  input  wire logic           rst_n,
  input  wire logic           start,
  input  wire logic [2:0]     lmode,       // 0 Q8_0, 1 Q8_K, 2 BF16/72, 3 BF16/64, 4 F32/36, 5 F32 -> FWHT
  input  wire logic [15:0]    K,
  input  wire logic [6:0]     n_tok,
  input  wire logic [8:0]     act_base,
  input  wire logic [8:0]     lpt,         // lines per token
  // activation stream
  input  wire logic           act_valid,
  input  wire logic [255:0]   act_data,    // byte i at [8i +: 8]
  output logic                act_ready,
  // line writes
  output logic                lw_valid,
  output logic [1:0]          lw_bank,
  output logic [8:0]          lw_addr,
  output logic [1199:0]       lw_data,
  // per-token exponent anchors
  output logic                em_we,
  output logic [5:0]          em_tok,
  output logic [7:0]          em_val,
  // FWHT input stream (lmode 5)
  output logic                fx_valid,
  output logic [127:0]        fx_data,
  output logic [15:0]         fx_tag,      // {token[5:0], vector index within the token[9:0]}
  output logic                busy
);
  import tf_core_pkg::*;

  // ---- geometry ------------------------------------------------------------------------------
  logic [8:0]  U;           // unit bytes
  logic [31:0] RB;          // row bytes (registered from the quasi-static lmode / K)
  logic [15:0] NU;          // units per row
  logic [31:0] RB_n, TOT;   // TOT = n_tok * RB (registered)
  always_comb begin
    case (lmode)
      3'd0: begin U = 9'd136; RB_n = (32'(K) * 32'd17) >> 4; NU = K >> 7; end
      3'd1: begin U = 9'd292; RB_n = (32'(K) * 32'd73) >> 6; NU = K >> 8; end
      3'd2: begin U = 9'd144; RB_n = 32'(K) * 32'd2; NU = {7'd0, lpt}; end     // ceil(2K / 144)
      3'd3: begin U = 9'd128; RB_n = 32'(K) * 32'd2; NU = {7'd0, lpt}; end     // ceil(2K / 128)
      default: begin U = 9'd144; RB_n = 32'(K) * 32'd4; NU = {7'd0, lpt}; end  // ceil(4K / 144)
    endcase
  end
  always_ff @(posedge clk) begin
    RB  <= RB_n;
    TOT <= 32'(n_tok) * RB;
  end

  logic        act;          // load in progress
  logic [31:0] total;        // B * RB bytes
  logic [31:0] real_rcvd;    // real bytes accepted
  logic [5:0]  t;            // token of the current unit
  logic [15:0] u;            // unit in the row
  // stream offsets kept as differences (WP-2.2b timing; rcvd = bytes shifted in incl. injected
  // zeros, us = offset of the current unit, row_end = end of its row):
  logic [31:0] ahead;        // rcvd - us   (>= 0: a unit is extracted only once fully shifted in)
  logic [31:0] rem;          // row_end - us
  logic        units_left;
  logic        xe_v;          // lr_data holds the first line of a unit (anchor pipeline input)
  // line register (lr_*) -> Q8_0 scale stages (la_*) -> line write outputs (lw_*)
  logic          lr_valid, lr_q80;
  logic [1:0]    lr_bank;
  logic [8:0]    lr_addr;
  logic [1199:0] lr_data;
  logic [63:0]   lr_d16;
  logic        xe_last;
  logic [5:0]  xe_tok;
  logic        pend2;        // Q8_K second half line pending
  logic [1199:0] pend_line;
  logic [8:0]  pend_addr;
  logic [1:0]  pend_bank;

  // ---- 11-beat shift register (byte i at [8i +: 8], newest beat = bytes 320..351) ---------------
  logic [2815:0] L;
  wire  is_fwht  = (lmode == 3'd5);
  wire  unit_due = act && !is_fwht && units_left && !pend2 && (32'(U) <= ahead);
  wire  all_real = (real_rcvd == total);
  wire  inject   = act && !is_fwht && units_left && !pend2 && !unit_due && all_real;

  // ---- FWHT pass-through (lmode 5): one 4-lane vector per cycle ---------------------------------
  logic        fx_ph;        // 0: may accept a beat, 1: second half of the held beat
  logic [127:0] fx_hi;
  logic [9:0]  fx_vec;
  logic [5:0]  fx_tok;
  logic [9:0]  fx_vpt;       // vectors per token
  always_comb fx_vpt = 10'(K >> 2);

  always_comb begin
    if (is_fwht) act_ready = act && !fx_ph && !all_real;
    else act_ready = act && !unit_due && !pend2 && !all_real;
  end
  wire take = act_valid & act_ready;

  // ---- extraction ----------------------------------------------------------------------------
  // the unit starts at byte o = 352 - ahead of L (ahead <= 352 while a unit is due)
  // (WP-2.2b P2 timing: ub is only used while a unit is due, when ahead <= 352 and ahead[31:9]
  // = 0, so the position compares use ahead[8:0]: one logic level less in front of lr_data)
  logic [2335:0] ub;         // unit bytes (up to 292)
  always_comb begin
    ub = '0;
    case (lmode)
      3'd0: for (int k = 0; k < 4; k++) if (ahead[8:0] == 9'(160 - 8*k)) ub[1087:0] = L[8*(192 + 8*k) +: 1088];
      3'd1: for (int k = 0; k < 8; k++) if (ahead[8:0] == 9'(320 - 4*k)) ub = L[8*(32 + 4*k) +: 2336];
      3'd3: ub[1023:0] = L[8*224 +: 1024];
      default: for (int k = 0; k < 2; k++) if (ahead[8:0] == 9'(160 - 16*k)) ub[1151:0] = L[8*(192 + 16*k) +: 1152];
    endcase
  end
  // valid bytes of this unit (row tail)
  logic [8:0] vb;
  always_comb vb = (rem < 32'(U)) ? 9'(rem) : U;
  logic [2335:0] ubm;
  always_comb begin
    ubm = ub;
    for (int i = 0; i < 292; i++) if (9'(i) >= vb) ubm[8*i +: 8] = 8'd0;
  end

  // line images of the unit
  logic [1199:0] line0, line1, ln;
  logic [63:0]   d16;
  always_comb begin
    line0 = '0;
    line1 = '0;
    ln    = '0;
    d16   = '0;
    case (lmode)
      3'd0: begin
        for (int s = 0; s < 4; s++) begin
          d16[16*s +: 16] = ubm[8*(34*s) +: 16];
          line0[256*s +: 256] = ubm[8*(34*s + 2) +: 256];
        end
        // A_s / ex'_lo (q80_line_scales) are inserted 2 stages later (lr -> la -> lw)
      end
      3'd1: begin
        for (int h = 0; h < 2; h++) begin
          ln = '0;
          ln[1023:0] = ubm[8*(4 + 128*h) +: 1024];
          ln[Q8K_D_LSB +: 32] = ubm[31:0];
          ln[Q8K_BS_LSB +: 128] = ubm[8*(260 + 16*h) +: 128];
          if (h == 0) line0 = ln; else line1 = ln;
        end
      end
      3'd2: line0[1151:0] = ubm[1151:0];
      3'd3: line0[1023:0] = ubm[1023:0];
      default: line0[1151:0] = ubm[1151:0];
    endcase
  end
  wire [8:0] line_n  = (lmode == 3'd1) ? 9'({u[7:0], 1'b0}) : 9'(u);
  wire [8:0] addr0   = act_base + 9'(t[5:2]) * lpt + line_n;
  wire       row_last = (u == NU - 16'd1);

  always_ff @(posedge clk) begin
    lr_valid <= 1'b0;
    xe_v     <= 1'b0;
    fx_valid <= 1'b0;
    if (start) begin
      act        <= 1'b1;
      total      <= TOT;
      ahead      <= 32'd0;
      real_rcvd  <= 32'd0;
      t          <= 6'd0;
      u          <= 16'd0;
      rem        <= RB;
      units_left <= 1'b1;
      pend2      <= 1'b0;
      fx_ph      <= 1'b0;
      fx_vec     <= 10'd0;
      fx_tok     <= 6'd0;
    end else if (act) begin
      // shift in a real or injected beat
      if (take || inject) L <= {take ? act_data : 256'd0, L[2815:256]};
      ahead <= ahead + ((take || inject) ? 32'd32 : 32'd0) - (!unit_due ? 32'd0 : row_last ? rem : 32'(U));
      if (take) real_rcvd <= real_rcvd + 32'd32;
      // second half line of a Q8_K block
      if (pend2) begin
        lr_valid <= 1'b1;
        lr_q80   <= 1'b0;
        lr_bank  <= pend_bank;
        lr_addr  <= pend_addr;
        lr_data  <= pend_line;
        pend2    <= 1'b0;
      end
      // extract one unit
      if (unit_due) begin
        lr_valid <= 1'b1;
        lr_q80   <= (lmode == 3'd0);
        lr_bank  <= t[1:0];
        lr_addr  <= addr0;
        lr_data  <= line0;
        lr_d16   <= d16;
        xe_v     <= (lmode != 3'd0);
        xe_last  <= row_last;
        xe_tok   <= t;
        if (lmode == 3'd1) begin
          pend2     <= 1'b1;
          pend_bank <= t[1:0];
          pend_addr <= addr0 + 9'd1;
          pend_line <= line1;
        end
        if (row_last) begin
          u        <= 16'd0;
          rem      <= RB;
          t        <= t + 6'd1;
          if (7'(t) == n_tok - 7'd1) units_left <= 1'b0;
        end else begin
          u        <= u + 16'd1;
          rem      <= rem - 32'(U);
        end
      end
      // FWHT stream
      if (is_fwht) begin
        if (take) begin
          fx_valid <= 1'b1;
          fx_data  <= act_data[127:0];
          fx_hi    <= act_data[255:128];
          fx_tag   <= {fx_tok, fx_vec};
          fx_ph    <= 1'b1;
          fx_vec   <= fx_vec + 10'd1;
        end else if (fx_ph) begin
          fx_valid <= 1'b1;
          fx_data  <= fx_hi;
          fx_tag   <= {fx_tok, fx_vec};
          fx_ph    <= 1'b0;
          if (fx_vec == fx_vpt - 10'd1) begin
            fx_vec <= 10'd0;
            fx_tok <= fx_tok + 6'd1;
          end else begin
            fx_vec <= fx_vec + 10'd1;
          end
        end
      end
      // completion
      if (is_fwht ? (all_real && !fx_ph && !take) : (!units_left && !pend2 && !unit_due)) act <= 1'b0;
    end
    if (!rst_n) begin
      act      <= 1'b0;
      lr_valid <= 1'b0;
      xe_v     <= 1'b0;
      fx_valid <= 1'b0;
      pend2    <= 1'b0;
      fx_ph    <= 1'b0;
    end
  end

  // ---- per-token exponent anchors (WP-2.2b timing: was a 72-deep compare chain on the unit) ----
  // Max over the row's elements of the effective exponent (>= 1), from the registered line image
  // (bytes past the row end are already zero there): 72 exponents registered (e0), then
  // 72 -> 18 -> 5 -> 1 and the running max.
  logic       e0_v, e0_last, e1_v, e1_last, e2_v, e2_last, e3_v, e3_last;
  logic [5:0] e0_tok, e1_tok, e2_tok, e3_tok;
  logic [7:0] e0_a [72];
  logic [7:0] e1_m [18], e2_m [5], e3_m, em_run;
  function automatic logic [7:0] max2(input logic [7:0] a, input logic [7:0] b);
    return (a > b) ? a : b;
  endfunction
  always_ff @(posedge clk) begin
    for (int j = 0; j < 72; j++) begin
      case (lmode)
        3'd1:    e0_a[j] <= (j == 0) ? f32_exp1(lr_data[Q8K_D_LSB +: 32]) : 8'd1;
        3'd2:    e0_a[j] <= bf16_exp1(lr_data[16*j +: 16]);
        3'd3:    e0_a[j] <= (j < 64) ? bf16_exp1(lr_data[16*j +: 16]) : 8'd1;
        default: e0_a[j] <= (j < 36) ? f32_exp1(lr_data[32*(j < 36 ? j : 0) +: 32]) : 8'd1;
      endcase
    end
    e0_v    <= xe_v;
    e0_last <= xe_last;
    e0_tok  <= xe_tok;
    for (int g = 0; g < 18; g++)
      e1_m[g] <= max2(max2(e0_a[4*g], e0_a[4*g + 1]), max2(e0_a[4*g + 2], e0_a[4*g + 3]));
    e1_v    <= e0_v;
    e1_last <= e0_last;
    e1_tok  <= e0_tok;
    for (int g = 0; g < 4; g++) e2_m[g] <= max2(max2(e1_m[4*g], e1_m[4*g + 1]), max2(e1_m[4*g + 2], e1_m[4*g + 3]));
    e2_m[4] <= max2(e1_m[16], e1_m[17]);
    e2_v    <= e1_v;
    e2_last <= e1_last;
    e2_tok  <= e1_tok;
    e3_m    <= max2(max2(max2(e2_m[0], e2_m[1]), max2(e2_m[2], e2_m[3])), e2_m[4]);
    e3_v    <= e2_v;
    e3_last <= e2_last;
    e3_tok  <= e2_tok;
    em_we   <= 1'b0;
    if (e3_v) begin
      if (e3_last) begin
        em_we  <= 1'b1;
        em_tok <= e3_tok;
        em_val <= max2(em_run, e3_m);
        em_run <= 8'd1;
      end else begin
        em_run <= max2(em_run, e3_m);
      end
    end
    if (start) em_run <= 8'd1;
    if (!rst_n) begin
      e0_v   <= 1'b0;
      e1_v   <= 1'b0;
      e2_v   <= 1'b0;
      e3_v   <= 1'b0;
      em_we  <= 1'b0;
      em_run <= 8'd1;
    end
  end

  // ---- Q8_0 line scales (q80_line_scales split in 2 stages; WP-2.2b timing) --------------------
  //   la: exponents (>= 1), ex'_lo = min, shift amounts; lw: A_s = +-sig << (ex' - ex'_lo)
  logic          la_valid, la_q80;
  logic [1:0]    la_bank;
  logic [8:0]    la_addr;
  logic [1199:0] la_data;
  logic [4:0]    la_lo;
  logic [4:0]    la_sh [4];
  logic [10:0]   la_sig [4];
  logic          la_sgn [4];
  always_ff @(posedge clk) begin
    logic [4:0] ex [4];
    logic [4:0] l01, l23, lo;
    for (int s = 0; s < 4; s++) ex[s] = f16_exp1(lr_d16[16*s +: 16]);
    l01 = (ex[1] < ex[0]) ? ex[1] : ex[0];
    l23 = (ex[3] < ex[2]) ? ex[3] : ex[2];
    lo  = (l23 < l01) ? l23 : l01;
    for (int s = 0; s < 4; s++) begin
      la_sh[s]  <= ex[s] - lo;
      la_sig[s] <= f16_sig(lr_d16[16*s +: 16]);
      la_sgn[s] <= lr_d16[16*s + 15];
    end
    la_lo    <= lo;
    la_valid <= lr_valid;
    la_q80   <= lr_q80;
    la_bank  <= lr_bank;
    la_addr  <= lr_addr;
    la_data  <= lr_data;
    if (!rst_n) la_valid <= 1'b0;
  end
  always_ff @(posedge clk) begin
    lw_valid <= la_valid;
    lw_bank  <= la_bank;
    lw_addr  <= la_addr;
    lw_data  <= la_data;
    if (la_q80) begin
      for (int s = 0; s < 4; s++) begin
        logic [40:0] a;
        a = 41'(la_sig[s]) << la_sh[s];
        lw_data[Q80_A_LSB + 41*s +: 41] <= la_sgn[s] ? -a : a;
      end
      lw_data[Q80_A_LSB + 164 +: 5] <= la_lo;
    end
    if (!rst_n) lw_valid <= 1'b0;
  end

  assign busy = act | lr_valid | la_valid | lw_valid | fx_valid | xe_v | e0_v | e1_v | e2_v | e3_v | em_we;
endmodule

`default_nettype wire
