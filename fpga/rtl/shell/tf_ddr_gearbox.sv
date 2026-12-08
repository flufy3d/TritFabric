// TritFabric WP-2.2b - PCIe beat (256 b = 4 qwords) <-> DDR4 word (576 b = 9 qwords) gearboxes.
// Both work on 64-bit lanes (every host buffer of a DDR op is 32-byte aligned and a word is
// 72 bytes, so all boundaries are qword boundaries) and sustain one PCIe beat per cycle.
// 9 beats <-> 4 words; the byte stream is the frozen ABI's: host byte 72*i + b = word i byte b.
// Timing (PCIe core clock, 256 MHz): each gearbox emits into a 4-deep output FIFO and only when
// that FIFO's registered count shows room, so the 13-lane shift / insert network and in_ready
// never depend combinationally on the downstream ready.

`default_nettype none

// beats -> words. `words` words are emitted, then the rest of the stream (the zero..3-qword
// pad of the final beat) is accepted and discarded until in_last.
module tf_gb_256to576 (
  input  wire logic          clk,
  input  wire logic          rst,
  input  wire logic          start,          // pulse: new transfer of `words` words
  input  wire logic [31:0]   words,
  input  wire logic          in_valid,
  output logic               in_ready,
  input  wire logic [255:0]  in_data,
  input  wire logic          in_last,
  output logic               out_valid,
  input  wire logic          out_ready,
  output logic [575:0]       out_word,
  output logic               busy             // transfer in progress (until the last word left)
);
  logic [63:0] q [13];
  logic [3:0]  fill;                          // qwords held (0..12)
  logic        ge9;                           // fill >= 9 (registered with fill)
  logic [31:0] left;                          // words still to emit
  logic        last1;                         // left == 1 (registered with left)
  logic        left_nz;                       // left != 0 (registered with left)
  logic        act;
  logic        seen_last;                     // in_last already taken
  logic        of_empty;
  logic [2:0]  of_cnt;
  logic [575:0] w9;

  always_comb for (int j = 0; j < 9; j++) w9[64*j +: 64] = q[j];
  wire        emit  = act && ge9 && left_nz && (of_cnt <= 3'd2);
  wire [3:0]  fa    = emit ? (fill - 4'd9) : fill;           // fill after this cycle's emit
  wire        drain = !left_nz || (last1 && emit);           // every word emitted after this cycle
  assign in_ready = act && !seen_last && (drain || (fa <= 4'd8));
  wire        take  = in_valid && in_ready;
  assign busy = act || !of_empty;

  tf_sfifo #(.W(576), .D(4)) u_of (
    .clk(clk), .rst(rst), .push(emit), .din(w9), .pop(out_valid && out_ready), .dout(out_word),
    .empty(of_empty), .full(), .count(of_cnt)
  );
  assign out_valid = !of_empty;

  always_ff @(posedge clk) begin
    if (start) begin
      act       <= 1'b1;
      seen_last <= 1'b0;
      left      <= words;
      last1     <= (words == 32'd1);
      left_nz   <= (words != 32'd0);
      fill      <= 4'd0;
      ge9       <= 1'b0;
    end else if (act) begin
      logic [3:0] nf;
      for (int j = 0; j < 13; j++) begin
        logic [63:0] sh;
        sh = emit ? ((j + 9 < 13) ? q[j + 9] : 64'd0) : q[j];
        if (take && !drain && (j >= int'(fa)) && (j < int'(fa) + 4)) q[j] <= in_data[64*(j - int'(fa)) +: 64];
        else q[j] <= sh;
      end
      if (emit) begin
        left    <= left - 32'd1;
        last1   <= (left == 32'd2);
        left_nz <= !last1;
      end
      nf = (take && !drain) ? (fa + 4'd4) : (drain ? 4'd0 : fa);
      fill <= nf;
      ge9  <= (nf >= 4'd9);
      if (take && in_last) seen_last <= 1'b1;
      // done once the whole input stream is in and every word is out
      if (drain && (seen_last || (take && in_last))) act <= 1'b0;
    end
    if (rst) begin
      act       <= 1'b0;
      seen_last <= 1'b0;
      fill      <= 4'd0;
      ge9       <= 1'b0;
      left      <= 32'd0;
      last1     <= 1'b0;
      left_nz   <= 1'b0;
    end
  end
endmodule

// words -> beats: emits ceil(9*words/4) beats; the final beat carries 2, 4, 6 or 8 dwords and
// out_last. `words` = 0 is not allowed (the caller sends its own terminator).
module tf_gb_576to256 (
  input  wire logic          clk,
  input  wire logic          rst,
  input  wire logic          start,
  input  wire logic [31:0]   words,
  input  wire logic          in_valid,
  output logic               in_ready,
  input  wire logic [575:0]  in_word,
  output logic               out_valid,
  input  wire logic          out_ready,
  output logic [255:0]       out_data,
  output logic [3:0]         out_nw,
  output logic               out_last,
  output logic               busy
);
  logic [63:0] q [13];
  logic [3:0]  fill;
  logic [31:0] left;                          // words still to accept
  logic        in_done;                       // left == 0 (registered)
  logic        act;
  logic        of_empty;
  logic [2:0]  of_cnt;
  logic [255:0] b4;
  logic [260:0] of_dout;

  always_comb for (int j = 0; j < 4; j++) b4[64*j +: 64] = q[j];
  wire        have  = (fill >= 4'd4) || (in_done && fill != 4'd0);
  wire        emit  = act && have && (of_cnt <= 3'd2);
  wire [3:0]  enw   = (fill >= 4'd4) ? 4'd8 : {fill[2:0], 1'b0};
  wire        elast = in_done && (fill <= 4'd4);
  wire [3:0]  fa    = emit ? ((fill >= 4'd4) ? fill - 4'd4 : 4'd0) : fill;
  assign in_ready = act && !in_done && (fa <= 4'd3);
  wire        take  = in_valid && in_ready;
  assign busy = act || !of_empty;

  tf_sfifo #(.W(261), .D(4)) u_of (
    .clk(clk), .rst(rst), .push(emit), .din({elast, enw, b4}), .pop(out_valid && out_ready), .dout(of_dout),
    .empty(of_empty), .full(), .count(of_cnt)
  );
  assign out_valid = !of_empty;
  assign out_data  = of_dout[255:0];
  assign out_nw    = of_dout[259:256];
  assign out_last  = of_dout[260];

  always_ff @(posedge clk) begin
    if (start) begin
      act     <= (words != 32'd0);
      left    <= words;
      in_done <= (words == 32'd0);
      fill    <= 4'd0;
    end else if (act) begin
      for (int j = 0; j < 13; j++) begin
        logic [63:0] sh;
        sh = emit ? ((j + 4 < 13) ? q[j + 4] : 64'd0) : q[j];
        if (take && (j >= int'(fa)) && (j < int'(fa) + 9)) q[j] <= in_word[64*(j - int'(fa)) +: 64];
        else q[j] <= sh;
      end
      if (take) begin
        left    <= left - 32'd1;
        in_done <= (left == 32'd1);
      end
      fill <= take ? (fa + 4'd9) : fa;
      if (emit && elast) act <= 1'b0;
    end
    if (rst) begin
      act     <= 1'b0;
      fill    <= 4'd0;
      left    <= 32'd0;
      in_done <= 1'b1;
    end
  end
endmodule

`default_nettype wire
