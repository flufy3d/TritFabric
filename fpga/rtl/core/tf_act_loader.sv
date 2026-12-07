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
  logic [31:0] RB;          // row bytes
  logic [15:0] NU;          // units per row
  always_comb begin
    case (lmode)
      3'd0: begin U = 9'd136; RB = 32'(K) * 32'd17 / 32'd16; NU = K >> 7; end
      3'd1: begin U = 9'd292; RB = 32'(K) * 32'd73 / 32'd64; NU = K >> 8; end
      3'd2: begin U = 9'd144; RB = 32'(K) * 32'd2; NU = 16'((32'(K) * 32'd2 + 32'd143) / 32'd144); end
      3'd3: begin U = 9'd128; RB = 32'(K) * 32'd2; NU = 16'((32'(K) * 32'd2 + 32'd127) / 32'd128); end
      default: begin U = 9'd144; RB = 32'(K) * 32'd4; NU = 16'((32'(K) * 32'd4 + 32'd143) / 32'd144); end
    endcase
  end

  logic        act;          // load in progress
  logic [31:0] total;        // B * RB bytes
  logic [31:0] rcvd;         // bytes shifted into the register (real + injected zeros)
  logic [31:0] real_rcvd;    // real bytes accepted
  logic [5:0]  t;            // token of the current unit
  logic [15:0] u;            // unit in the row
  logic [31:0] us;           // stream offset of the unit
  logic [31:0] row_end;
  logic        units_left;
  logic [7:0]  emax_run;
  logic        pend2;        // Q8_K second half line pending
  logic [1199:0] pend_line;
  logic [8:0]  pend_addr;
  logic [1:0]  pend_bank;

  // ---- 11-beat shift register (byte i at [8i +: 8], newest beat = bytes 320..351) ---------------
  logic [2815:0] L;
  wire  is_fwht  = (lmode == 3'd5);
  wire  unit_due = act && !is_fwht && units_left && !pend2 && (us + 32'(U) <= rcvd);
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
  logic [9:0]  o;            // byte offset of the unit in L
  always_comb o = 10'(32'd352 - (rcvd - us));
  logic [2335:0] ub;         // unit bytes (up to 292)
  always_comb begin
    ub = '0;
    case (lmode)
      3'd0: for (int k = 0; k < 4; k++) if (o == 10'(192 + 8*k)) ub[1087:0] = L[8*(192 + 8*k) +: 1088];
      3'd1: for (int k = 0; k < 8; k++) if (o == 10'(32 + 4*k)) ub = L[8*(32 + 4*k) +: 2336];
      3'd3: ub[1023:0] = L[8*224 +: 1024];
      default: for (int k = 0; k < 2; k++) if (o == 10'(192 + 16*k)) ub[1151:0] = L[8*(192 + 16*k) +: 1152];
    endcase
  end
  // valid bytes of this unit (row tail)
  logic [8:0] vb;
  always_comb vb = ((row_end - us) < 32'(U)) ? 9'(row_end - us) : U;
  logic [2335:0] ubm;
  always_comb begin
    ubm = ub;
    for (int i = 0; i < 292; i++) if (9'(i) >= vb) ubm[8*i +: 8] = 8'd0;
  end

  // line images + exponent of the unit
  logic [1199:0] line0, line1, ln;
  logic [7:0]    uemax;
  logic [63:0]   d16;
  always_comb begin
    line0 = '0;
    line1 = '0;
    ln    = '0;
    d16   = '0;
    uemax = 8'd1;
    case (lmode)
      3'd0: begin
        for (int s = 0; s < 4; s++) begin
          d16[16*s +: 16] = ubm[8*(34*s) +: 16];
          line0[256*s +: 256] = ubm[8*(34*s + 2) +: 256];
        end
        line0[Q80_A_LSB +: 169] = q80_line_scales(d16);
      end
      3'd1: begin
        for (int h = 0; h < 2; h++) begin
          ln = '0;
          ln[1023:0] = ubm[8*(4 + 128*h) +: 1024];
          ln[Q8K_D_LSB +: 32] = ubm[31:0];
          ln[Q8K_BS_LSB +: 128] = ubm[8*(260 + 16*h) +: 128];
          if (h == 0) line0 = ln; else line1 = ln;
        end
        uemax = f32_exp1(ubm[31:0]);
      end
      3'd2: begin
        line0[1151:0] = ubm[1151:0];
        for (int i = 0; i < 72; i++) if (bf16_exp1(ubm[16*i +: 16]) > uemax) uemax = bf16_exp1(ubm[16*i +: 16]);
      end
      3'd3: begin
        line0[1023:0] = ubm[1023:0];
        for (int i = 0; i < 64; i++) if (bf16_exp1(ubm[16*i +: 16]) > uemax) uemax = bf16_exp1(ubm[16*i +: 16]);
      end
      default: begin
        line0[1151:0] = ubm[1151:0];
        for (int i = 0; i < 36; i++) if (f32_exp1(ubm[32*i +: 32]) > uemax) uemax = f32_exp1(ubm[32*i +: 32]);
      end
    endcase
  end
  wire [8:0] line_n  = (lmode == 3'd1) ? 9'({u[7:0], 1'b0}) : 9'(u);
  wire [8:0] addr0   = act_base + 9'(t[5:2]) * lpt + line_n;
  wire       row_last = (u == NU - 16'd1);
  wire [7:0] em_new  = (uemax > emax_run) ? uemax : emax_run;

  always_ff @(posedge clk) begin
    lw_valid <= 1'b0;
    em_we    <= 1'b0;
    fx_valid <= 1'b0;
    if (start) begin
      act        <= 1'b1;
      total      <= 32'(n_tok) * RB;
      rcvd       <= 32'd0;
      real_rcvd  <= 32'd0;
      t          <= 6'd0;
      u          <= 16'd0;
      us         <= 32'd0;
      row_end    <= RB;
      units_left <= 1'b1;
      emax_run   <= 8'd1;
      pend2      <= 1'b0;
      fx_ph      <= 1'b0;
      fx_vec     <= 10'd0;
      fx_tok     <= 6'd0;
    end else if (act) begin
      // shift in a real or injected beat
      if (take || inject) begin
        L    <= {take ? act_data : 256'd0, L[2815:256]};
        rcvd <= rcvd + 32'd32;
      end
      if (take) real_rcvd <= real_rcvd + 32'd32;
      // second half line of a Q8_K block
      if (pend2) begin
        lw_valid <= 1'b1;
        lw_bank  <= pend_bank;
        lw_addr  <= pend_addr;
        lw_data  <= pend_line;
        pend2    <= 1'b0;
      end
      // extract one unit
      if (unit_due) begin
        lw_valid <= 1'b1;
        lw_bank  <= t[1:0];
        lw_addr  <= addr0;
        lw_data  <= line0;
        if (lmode == 3'd1) begin
          pend2     <= 1'b1;
          pend_bank <= t[1:0];
          pend_addr <= addr0 + 9'd1;
          pend_line <= line1;
        end
        if (row_last) begin
          if (lmode != 3'd0) begin
            em_we  <= 1'b1;
            em_tok <= t;
            em_val <= em_new;
          end
          emax_run <= 8'd1;
          u        <= 16'd0;
          us       <= row_end;
          row_end  <= row_end + RB;
          t        <= t + 6'd1;
          if (7'(t) == n_tok - 7'd1) units_left <= 1'b0;
        end else begin
          emax_run <= em_new;
          u        <= u + 16'd1;
          us       <= us + 32'(U);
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
      lw_valid <= 1'b0;
      em_we    <= 1'b0;
      fx_valid <= 1'b0;
      pend2    <= 1'b0;
      fx_ph    <= 1'b0;
    end
  end
  assign busy = act | lw_valid | fx_valid;
endmodule

`default_nettype wire
