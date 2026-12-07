// TritFabric — WP-2.1 frozen host <-> FPGA 1768 ABI package.
//
// Bit-for-bit mirror of host/include/tritfabric/fpga_protocol.hpp (same names, upper snake
// case, same values). Normative text: fpga/spec/ddr4_map_and_abi.md.
//
// Byte order: byte i of a descriptor / completion record / DDR4 word is bits [8i+7:8i] of the
// packed vector. A SystemVerilog packed struct puts its FIRST member at the MSBs, so the structs
// below list the fields in REVERSE memory order (last C++ field first). A 512-bit descriptor is
// two 256-bit Avalon-MM beats: beat 0 = desc[255:0] (bytes 0..31), beat 1 = desc[511:256].
`ifndef TF_ABI_PKG_SV
`define TF_ABI_PKG_SV

package tf_abi_pkg;

  // ---- ABI identity --------------------------------------------------------------------------
  localparam logic [31:0] TF_ABI_VERSION   = 32'h0001_0000;
  localparam logic [31:0] TF_SHELL_ID      = 32'h5446_0100;
  localparam logic [31:0] TF_PCIE_ID       = 32'h5043_4945;
  localparam logic [31:0] TF_CAP_DDR4      = 32'h0000_0001;
  localparam logic [31:0] TF_CAP_I2C       = 32'h0000_0002;
  localparam logic [31:0] TF_CAP_PR        = 32'h0000_0004;
  localparam logic [31:0] TF_CAP_FLASH     = 32'h0000_0008;
  localparam logic [31:0] TF_CAP_DMA       = 32'h0000_0010;
  localparam logic [31:0] TF_CAPS          = 32'h0000_0011;
  localparam logic [31:0] TF_CAPS2         = 32'h0000_0000;
  localparam logic [15:0] TF_PCIE_VENDOR_ID = 16'h1172;
  localparam logic [15:0] TF_PCIE_DEVICE_ID = 16'hE003;

  // ---- BAR0 register byte offsets ------------------------------------------------------------
  localparam logic [15:0] TF_REG_SHELL_ID       = 16'h0000;
  localparam logic [15:0] TF_REG_CAPS           = 16'h0004;
  localparam logic [15:0] TF_REG_CAPS2          = 16'h0008;
  localparam logic [15:0] TF_REG_PORT_INDEX     = 16'h000C;
  localparam logic [15:0] TF_REG_SCRATCH        = 16'h0010;
  localparam logic [15:0] TF_REG_COUNTER        = 16'h0030;
  localparam logic [15:0] TF_REG_ID             = 16'h0040;
  localparam logic [15:0] TF_REG_TEMP           = 16'h0050;
  localparam logic [15:0] TF_REG_VERSION        = 16'h0060;
  localparam logic [15:0] TF_REG_CLK_HZ         = 16'h0064;
  localparam logic [15:0] TF_REG_ACT_BUF_BYTES  = 16'h0068;
  localparam logic [15:0] TF_REG_CHUNK_SHIFT    = 16'h006C;
  localparam logic [15:0] TF_REG_CHUNK_COUNT    = 16'h0070;
  localparam logic [15:0] TF_REG_TIME_LO        = 16'h0074;
  localparam logic [15:0] TF_REG_TIME_HI        = 16'h0078;
  localparam logic [15:0] TF_REG_DOORBELL       = 16'h0080;
  localparam logic [15:0] TF_REG_STATUS         = 16'h0084;
  localparam logic [15:0] TF_REG_ERR_FLAGS      = 16'h0088;
  localparam logic [15:0] TF_REG_ERR_SEQ        = 16'h008C;
  localparam logic [15:0] TF_REG_RING_BASE_LO   = 16'h0090;
  localparam logic [15:0] TF_REG_RING_BASE_HI   = 16'h0094;
  localparam logic [15:0] TF_REG_RING_SIZE_LOG2 = 16'h0098;
  localparam logic [15:0] TF_REG_RING_CTRL      = 16'h009C;
  localparam logic [15:0] TF_REG_RING_HEAD      = 16'h00A0;
  localparam logic [15:0] TF_REG_RING_TAIL      = 16'h00A4;
  localparam logic [15:0] TF_REG_HEAD_WB_LO     = 16'h00A8;
  localparam logic [15:0] TF_REG_HEAD_WB_HI     = 16'h00AC;
  localparam logic [15:0] TF_REG_DESC_DONE      = 16'h00B0;
  localparam logic [15:0] TF_REG_BUSY_CYCLES    = 16'h00B4;
  localparam logic [15:0] TF_REG_DDR_RD_CH0     = 16'h00B8;
  localparam logic [15:0] TF_REG_DDR_RD_CH1     = 16'h00BC;
  localparam logic [15:0] TF_REG_DDR_STATUS     = 16'h0200;
  localparam logic [15:0] TF_REG_DDR_QUIESCE    = 16'h0204;
  localparam logic [15:0] TF_REG_DDR_INFO       = 16'h021C;
  localparam logic [15:0] TF_REG_DDR_WORDS_CH   = 16'h0240;
  localparam logic [15:0] TF_REG_DDR_WORD_BYTES = 16'h0244;
  localparam logic [15:0] TF_REG_DDR_CLK_HZ     = 16'h0248;
  localparam logic [15:0] TF_REG_MAP_HASH_LO    = 16'h0250;
  localparam logic [15:0] TF_REG_MAP_HASH_HI    = 16'h0254;
  localparam logic [15:0] TF_REG_CHUNK_TABLE    = 16'h1000;
  localparam int unsigned TF_REG_CHUNK_TABLE_ENTRIES = 64;
  localparam int unsigned TF_REG_BAR0_BYTES     = 65536;

  // DOORBELL commands ([31:28]); [15:0] = new tail
  localparam logic [3:0] TF_DB_TAIL  = 4'h0;
  localparam logic [3:0] TF_DB_RESET = 4'h1;
  localparam logic [3:0] TF_DB_ABORT = 4'h2;
  localparam int unsigned TF_DB_CMD_SHIFT = 28;

  // STATUS bits
  localparam int unsigned TF_ST_RING_ENABLED = 0;
  localparam int unsigned TF_ST_BUSY         = 1;
  localparam int unsigned TF_ST_IDLE         = 2;
  localparam int unsigned TF_ST_ERROR        = 3;
  localparam int unsigned TF_ST_DDR_READY    = 4;
  localparam int unsigned TF_ST_QUIESCED     = 5;

  // DDR_STATUS bits
  localparam int unsigned TF_DDR_CH0_CAL_PASS = 0;
  localparam int unsigned TF_DDR_CH1_CAL_PASS = 1;
  localparam int unsigned TF_DDR_CH0_CAL_FAIL = 2;
  localparam int unsigned TF_DDR_CH1_CAL_FAIL = 3;
  localparam int unsigned TF_DDR_ECC_OFF      = 8;

  // ---- Host DMA chunks -----------------------------------------------------------------------
  localparam int unsigned TF_CHUNK_SHIFT_BITS = 22;
  localparam int unsigned TF_CHUNK_COUNT_MAX  = 64;
  localparam int unsigned TF_HOST_WINDOW_BIT  = 63;

  // ---- DDR4 geometry -------------------------------------------------------------------------
  localparam int unsigned TF_DDR_CHANNELS    = 2;
  localparam int unsigned TF_DDR_WORD_BYTES  = 72;
  localparam int unsigned TF_DDR_WORD_BITS   = 576;
  localparam int unsigned TF_DDR_ADDR_BITS   = 25;
  localparam int unsigned TF_DDR_WORDS_PER_CH = 33554432;
  localparam int unsigned TF_DDR_USER_CLK_HZ = 266666667;
  localparam logic [31:0] TF_DDR_INFO_VALUE  = 32'h0855_1948;
  localparam int unsigned TF_DDR_BURST_WORDS = 8;

  typedef logic [TF_DDR_WORD_BITS-1:0] tf_ddr_word_t;
  typedef logic [TF_DDR_ADDR_BITS-1:0] tf_ddr_addr_t;

  // ---- Opcodes / activation formats / flags --------------------------------------------------
  typedef enum logic [7:0] {
    TF_OP_NOP             = 8'h00,
    TF_OP_DMA_H2D_DDR     = 8'h01,
    TF_OP_DMA_D2H_DDR     = 8'h02,
    TF_OP_GEMM_PTQ1       = 8'h10,
    TF_OP_GEMM_Q4K        = 8'h11,
    TF_OP_GEMM_Q6K        = 8'h12,
    TF_OP_GEMM_BF16_FOR32 = 8'h13,
    TF_OP_GEMM_BF16_RAW   = 8'h14,
    TF_OP_GEMM_F32        = 8'h15,
    TF_OP_LM_HEAD_Q6K     = 8'h16
  } tf_op_e;

  typedef enum logic [7:0] {
    TF_ACT_F32  = 8'd0,
    TF_ACT_Q8_0 = 8'd1,
    TF_ACT_Q8_K = 8'd2,
    TF_ACT_BF16 = 8'd3
  } tf_act_fmt_e;

  localparam int unsigned TF_FL_FWHT_IN   = 0;
  localparam int unsigned TF_FL_FUSED_FFN = 1;
  localparam int unsigned TF_FL_PROJ_LSB  = 2;   // [3:2]
  localparam int unsigned TF_FL_PROJ_MSB  = 3;
  localparam int unsigned TF_FL_TOPK      = 4;
  localparam int unsigned TF_FL_SLOT_LAYOUT = 5;
  localparam int unsigned TF_FL_FOR32_DIR = 6;
  localparam int unsigned TF_FL_NO_STATUS = 14;
  localparam int unsigned TF_FL_FENCE     = 15;
  localparam logic [1:0]  TF_PROJ_GATE    = 2'd0;
  localparam logic [1:0]  TF_PROJ_UP      = 2'd1;
  localparam logic [1:0]  TF_PROJ_DOWN    = 2'd2;

  localparam int unsigned TF_DESC_BYTES      = 64;
  localparam int unsigned TF_DESC_BEAT_BYTES = 32;
  localparam int unsigned TF_MAX_BATCH       = 64;
  localparam int unsigned TF_MAX_TOPK        = 32;
  localparam int unsigned TF_RING_SIZE_LOG2_MIN = 4;
  localparam int unsigned TF_RING_SIZE_LOG2_MAX = 12;

  // ---- 64-byte descriptor (fields in REVERSE memory order: last field = MSBs) ----------------
  typedef struct packed {
    logic [63:0] host_status_bus_addr;  // bytes 0x38..0x3F  bits [511:448]
    logic [63:0] host_out_bus_addr;     // bytes 0x30..0x37  bits [447:384]
    logic [63:0] host_act_bus_addr;     // bytes 0x28..0x2F  bits [383:320]
    logic [31:0] aux32;                 // bytes 0x24..0x27  bits [319:288]
    logic [31:0] ch1_word_count;        // bytes 0x20..0x23  bits [287:256]
    logic [31:0] ch0_word_count;        // bytes 0x1C..0x1F  bits [255:224]
    logic [31:0] ch1_word_addr;         // bytes 0x18..0x1B  bits [223:192]
    logic [31:0] ch0_word_addr;         // bytes 0x14..0x17  bits [191:160]
    logic [31:0] cols_k;                // bytes 0x10..0x13  bits [159:128]
    logic [31:0] rows_per_ch;           // bytes 0x0C..0x0F  bits [127:96]
    logic [15:0] aux16;                 // bytes 0x0A..0x0B  bits [95:80]
    logic [15:0] batch_b;               // bytes 0x08..0x09  bits [79:64]
    logic [15:0] flags;                 // bytes 0x06..0x07  bits [63:48]
    logic [7:0]  act_fmt;               // byte  0x05        bits [47:40]
    logic [7:0]  op;                    // byte  0x04        bits [39:32]
    logic [31:0] seq_id;                // bytes 0x00..0x03  bits [31:0]
  } tf_fpga_desc_t;

  // LSB position of each descriptor field (identical to fpga::desc_bit in the C++ header)
  localparam int unsigned TF_DESC_BIT_SEQ_ID           = 0;
  localparam int unsigned TF_DESC_BIT_OP               = 32;
  localparam int unsigned TF_DESC_BIT_ACT_FMT          = 40;
  localparam int unsigned TF_DESC_BIT_FLAGS            = 48;
  localparam int unsigned TF_DESC_BIT_BATCH_B          = 64;
  localparam int unsigned TF_DESC_BIT_AUX16            = 80;
  localparam int unsigned TF_DESC_BIT_ROWS_PER_CH      = 96;
  localparam int unsigned TF_DESC_BIT_COLS_K           = 128;
  localparam int unsigned TF_DESC_BIT_CH0_WORD_ADDR    = 160;
  localparam int unsigned TF_DESC_BIT_CH1_WORD_ADDR    = 192;
  localparam int unsigned TF_DESC_BIT_CH0_WORD_COUNT   = 224;
  localparam int unsigned TF_DESC_BIT_CH1_WORD_COUNT   = 256;
  localparam int unsigned TF_DESC_BIT_AUX32            = 288;
  localparam int unsigned TF_DESC_BIT_HOST_ACT_BUS_ADDR    = 320;
  localparam int unsigned TF_DESC_BIT_HOST_OUT_BUS_ADDR    = 384;
  localparam int unsigned TF_DESC_BIT_HOST_STATUS_BUS_ADDR = 448;

  // ---- 16-byte TXS completion record ---------------------------------------------------------
  typedef struct packed {
    logic [31:0] err_flags;  // bytes 0xC..0xF  bits [127:96]
    logic [31:0] cycles_hi;  // bytes 0x8..0xB  bits [95:64]
    logic [31:0] cycles_lo;  // bytes 0x4..0x7  bits [63:32]
    logic [31:0] seq_id;     // bytes 0x0..0x3  bits [31:0]  (written LAST)
  } tf_fpga_status_t;

  localparam int unsigned TF_ERR_BAD_OP       = 0;
  localparam int unsigned TF_ERR_BAD_ADDR     = 1;
  localparam int unsigned TF_ERR_BAD_SHAPE    = 2;
  localparam int unsigned TF_ERR_DDR_NOT_READY = 3;
  localparam int unsigned TF_ERR_PCIE_READ    = 4;
  localparam int unsigned TF_ERR_FOR32_DECODE = 5;
  localparam int unsigned TF_ERR_TIMEOUT      = 6;
  localparam int unsigned TF_ERR_ABORTED      = 7;
  localparam int unsigned TF_ERR_QUIESCED     = 8;
  localparam int unsigned TF_ERR_WORD_COUNT   = 9;
  localparam int unsigned TF_ERR_ANY          = 31;

  // ---- 72-byte packing geometry --------------------------------------------------------------
  localparam int unsigned TF_Q4K_BLOCK_BYTES    = 144;
  localparam int unsigned TF_Q6K_BLOCK_BYTES    = 210;
  localparam int unsigned TF_Q6K_BUNDLE_ROWS    = 3;
  localparam int unsigned TF_PTQ1_BLOCK_BYTES   = 28;
  localparam int unsigned TF_PTQ1_BUNDLE_BLOCKS = 64;
  localparam int unsigned TF_PTQ1_BUNDLE_WORDS  = 25;
  localparam int unsigned TF_BF16_PER_WORD      = 36;
  localparam int unsigned TF_F32_PER_WORD       = 18;
  localparam int unsigned TF_FOR32_BLOCK        = 32;
  localparam int unsigned TF_FOR32_HDR_BITS     = 12;
  localparam int unsigned TF_FOR32_RAW_BITS     = 256;
  localparam int unsigned TF_FOR32_MAX_WIDTH    = 8;
  localparam int unsigned TF_FOR32_DIR_PER_WORD = 18;

  localparam int unsigned TF_EXP_GU_BUNDLES_PER_CH = 64;
  localparam int unsigned TF_EXP_DN_BUNDLES_PER_CH = 64;
  localparam int unsigned TF_EXP_GU_WORDS_PER_CH   = 3200;
  localparam int unsigned TF_EXP_DN_WORDS_PER_CH   = 1600;
  localparam int unsigned TF_EXP_SLOT_WORDS_PER_CH = 4800;

  // FOR-32 block header: min_exp = hdr[7:0], width_k = hdr[11:8]; block length in bits.
  function automatic int unsigned tf_for32_block_bits(input logic [3:0] width_k);
    return TF_FOR32_HDR_BITS + TF_FOR32_RAW_BITS + 32 * int'(width_k);
  endfunction

  // Reassemble BF16 lane i of a FOR-32 block: raw byte = {sign, mant[6:0]}, exp = min_exp + delta.
  function automatic logic [15:0] tf_for32_bf16(input logic [7:0] raw, input logic [7:0] min_exp,
                                                input logic [7:0] delta);
    logic [7:0] e;
    e = min_exp + delta;
    return {raw[7], e, raw[6:0]};
  endfunction

endpackage : tf_abi_pkg

`endif  // TF_ABI_PKG_SV
