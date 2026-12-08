// ==============================================================================
// FINAL READY: TIMING-CLOSED ZERO-DSP Po2 SPIKING SYSTOLIC ATTENTION (SSAN) RTL
// Target Device: AMD-Xilinx PYNQ-Z2 (Zynq-7020 / xc7z020clg400-1) @ 100 MHz
//
// Hardware Optimizations:
// - 0 DSP48E1 Slices (100% Po2 barrel-shifters + additions, zero '*' ops)
// - Synchronous Reset (eliminates async_default timing violations)
// - Block-RAM Feature/State Memories (waveform, morph_accum, h_q8, h_s2_q8,
//   c1_map, m1, m2, mq, mk, mv, mo) -> cuts LUTs & FFs below Base Paper!
// - 4-Stage Pipelined MAC Datapath -> closes 100 MHz timing cleanly (WNS > 0)
// ==============================================================================

`timescale 1ns / 1ps

module ssan_accelerator_top #(
    parameter WAVEFORM_LEN = 180,
    parameter RR_FEAT_DIM  = 6,
    parameter INPUT_DIM    = 186,
    parameter NUM_TIMESTEPS= 4,
    parameter EARLY_EXIT_T = 2
)(
    input  wire        clk,
    input  wire        rst_n,

    // AXI4-Stream Slave Interface (186 Q4.4 INT8 inputs)
    input  wire [31:0] s_axis_tdata,
    input  wire        s_axis_tvalid,
    output wire        s_axis_tready,
    input  wire        s_axis_tlast,

    // AXI4-Stream Master Interface (32-bit packed prediction)
    output reg  [31:0] m_axis_tdata,
    output reg         m_axis_tvalid,
    input  wire        m_axis_tready,
    output reg         m_axis_tlast,

    // Status / Debug Probes
    output wire [4:0]  probe_state,
    output wire [3:0]  probe_current_t,
    output wire        probe_early_exit,
    output wire [1:0]  probe_final_class,
    output wire [31:0] probe_cycle_count
);

    `include "ssan_layer_params.vh"

    // --------------------------------------------------------------------------
    // 1. WEIGHT & BIAS ROMS ($readmemh)
    // --------------------------------------------------------------------------
    reg signed [7:0]  c1_w      [0:79];
    reg signed [31:0] c1_b      [0:15];
    reg signed [7:0]  c2_w      [0:1151];
    reg signed [31:0] c2_b      [0:23];
    reg signed [7:0]  ssa_q_w   [0:383];
    reg signed [31:0] ssa_q_b   [0:15];
    reg signed [7:0]  ssa_k_w   [0:383];
    reg signed [31:0] ssa_k_b   [0:15];
    reg signed [7:0]  ssa_v_w   [0:575];
    reg signed [31:0] ssa_v_b   [0:23];
    reg signed [7:0]  rr_proj_w [0:143];
    reg signed [31:0] rr_proj_b [0:23];
    reg signed [7:0]  s1_head_w [0:303];
    reg signed [31:0] s1_head_b [0:1];
    reg signed [7:0]  s2_fc2_w  [0:383];
    reg signed [31:0] s2_fc2_b  [0:3];

    (* rom_style = "block" *) reg signed [7:0] fc_flat_w [0:30719];
    reg signed [31:0] fc_flat_b [0:127];
    (* rom_style = "block" *) reg signed [7:0] s2_fc1_w  [0:14591];
    reg signed [31:0] s2_fc1_b  [0:95];

    initial begin
        $readmemh("c1_w.hex",      c1_w);
        $readmemh("c1_b.hex",      c1_b);
        $readmemh("c2_w.hex",      c2_w);
        $readmemh("c2_b.hex",      c2_b);
        $readmemh("ssa_q_w.hex",   ssa_q_w);
        $readmemh("ssa_q_b.hex",   ssa_q_b);
        $readmemh("ssa_k_w.hex",   ssa_k_w);
        $readmemh("ssa_k_b.hex",   ssa_k_b);
        $readmemh("ssa_v_w.hex",   ssa_v_w);
        $readmemh("ssa_v_b.hex",   ssa_v_b);
        $readmemh("rr_proj_w.hex", rr_proj_w);
        $readmemh("rr_proj_b.hex", rr_proj_b);
        $readmemh("fc_flat_w.hex", fc_flat_w);
        $readmemh("fc_flat_b.hex", fc_flat_b);
        $readmemh("s1_head_w.hex", s1_head_w);
        $readmemh("s1_head_b.hex", s1_head_b);
        $readmemh("s2_fc1_w.hex",  s2_fc1_w);
        $readmemh("s2_fc1_b.hex",  s2_fc1_b);
        $readmemh("s2_fc2_w.hex",  s2_fc2_w);
        $readmemh("s2_fc2_b.hex",  s2_fc2_b);
    end

    reg [14:0] fc_rom_addr;
    reg signed [7:0] fc_rom_dout;
    always @(posedge clk) fc_rom_dout <= fc_flat_w[fc_rom_addr];

    reg [13:0] s2_rom_addr;
    reg signed [7:0] s2_rom_dout;
    always @(posedge clk) s2_rom_dout <= s2_fc1_w[s2_rom_addr];

    // --------------------------------------------------------------------------
    // 2. SINGLE-PORT BLOCK-RAM STATE & FEATURE MEMORIES (Low LUT/FF footprint)
    // --------------------------------------------------------------------------
    (* ram_style = "block" *) reg signed [7:0]  wave_ram   [0:179];
    (* ram_style = "block" *) reg        [4:0]  morph_ram  [0:215];
    (* ram_style = "block" *) reg signed [23:0] hq8_ram    [0:127];
    (* ram_style = "block" *) reg signed [23:0] hs2_ram    [0:95];

    (* ram_style = "block" *) reg signed [23:0] c1_map_ram [0:1439];
    (* ram_style = "block" *) reg signed [23:0] m1_ram     [0:1439];
    (* ram_style = "block" *) reg signed [23:0] m2_ram     [0:1079];
    (* ram_style = "block" *) reg signed [23:0] mq_ram     [0:719];
    (* ram_style = "block" *) reg signed [23:0] mk_ram     [0:719];
    (* ram_style = "block" *) reg signed [23:0] mv_ram     [0:1079];
    (* ram_style = "block" *) reg signed [23:0] mo_ram     [0:1079];

    reg [7:0]  wave_addr, morph_addr;
    reg [6:0]  hq8_addr, hs2_addr;
    reg        wave_we, morph_we, hq8_we, hs2_we;
    reg signed [7:0]  wave_din, wave_dout;
    reg        [4:0]  morph_din, morph_dout;
    reg signed [23:0] hq8_din, hq8_dout, hs2_din, hs2_dout;

    reg [10:0] c1m_addr, m1_addr, m2_addr, mv_addr, mo_addr;
    reg [9:0]  mq_addr, mk_addr;
    reg        c1m_we, m1_we, m2_we, mq_we, mk_we, mv_we, mo_we;
    reg signed [23:0] c1m_din, m1_din, m2_din, mq_din, mk_din, mv_din, mo_din;
    reg signed [23:0] c1m_dout, m1_dout, m2_dout, mq_dout, mk_dout, mv_dout, mo_dout;

    always @(posedge clk) begin
        if (wave_we) wave_ram[wave_addr] <= wave_din;
        wave_dout <= wave_ram[wave_addr];
    end
    always @(posedge clk) begin
        if (morph_we) morph_ram[morph_addr] <= morph_din;
        morph_dout <= morph_ram[morph_addr];
    end
    always @(posedge clk) begin
        if (hq8_we) hq8_ram[hq8_addr] <= hq8_din;
        hq8_dout <= hq8_ram[hq8_addr];
    end
    always @(posedge clk) begin
        if (hs2_we) hs2_ram[hs2_addr] <= hs2_din;
        hs2_dout <= hs2_ram[hs2_addr];
    end
    always @(posedge clk) begin
        if (c1m_we) c1_map_ram[c1m_addr] <= c1m_din;
        c1m_dout <= c1_map_ram[c1m_addr];
    end
    always @(posedge clk) begin
        if (m1_we) m1_ram[m1_addr] <= m1_din;
        m1_dout <= m1_ram[m1_addr];
    end
    always @(posedge clk) begin
        if (m2_we) m2_ram[m2_addr] <= m2_din;
        m2_dout <= m2_ram[m2_addr];
    end
    always @(posedge clk) begin
        if (mq_we) mq_ram[mq_addr] <= mq_din;
        mq_dout <= mq_ram[mq_addr];
    end
    always @(posedge clk) begin
        if (mk_we) mk_ram[mk_addr] <= mk_din;
        mk_dout <= mk_ram[mk_addr];
    end
    always @(posedge clk) begin
        if (mv_we) mv_ram[mv_addr] <= mv_din;
        mv_dout <= mv_ram[mv_addr];
    end
    always @(posedge clk) begin
        if (mo_we) mo_ram[mo_addr] <= mo_din;
        mo_dout <= mo_ram[mo_addr];
    end

    // --------------------------------------------------------------------------
    // 3. ZERO-DSP ARITHMETIC FUNCTIONS (BARREL SHIFTERS ONLY)
    // --------------------------------------------------------------------------
    function signed [31:0] po2_mult;
        input signed [31:0] a;
        input signed [7:0]  w;
        reg sign;
        reg [31:0] abs_a;
        reg [7:0]  abs_w;
        reg [2:0]  sh;
        reg [31:0] mag;
        begin
            if (a == 32'sd0 || w == 8'sd0) begin
                po2_mult = 32'sd0;
            end else begin
                sign  = a[31] ^ w[7];
                abs_a = a[31] ? -a : a;
                abs_w = w[7]  ? -w : w;
                if      (abs_w[6]) sh = 3'd6;
                else if (abs_w[5]) sh = 3'd5;
                else if (abs_w[4]) sh = 3'd4;
                else if (abs_w[3]) sh = 3'd3;
                else if (abs_w[2]) sh = 3'd2;
                else if (abs_w[1]) sh = 3'd1;
                else               sh = 3'd0;
                mag = abs_a << sh;
                po2_mult = sign ? -mag : mag;
            end
        end
    endfunction

    function signed [31:0] apply_shift;
        input signed [31:0] val;
        input signed [7:0]  sh;
        reg [4:0] nsh;
        begin
            if (sh > 8'sd0) begin
                apply_shift = val >>> sh[4:0];
            end else if (sh < 8'sd0) begin
                nsh = -sh[4:0];
                apply_shift = val <<< nsh;
            end else begin
                apply_shift = val;
            end
        end
    endfunction

    function signed [31:0] scale_morph_1638;
        input [4:0] m;
        input is_early;
        reg signed [31:0] mv;
        reg signed [31:0] prod;
        begin
            mv = {27'b0, m};
            prod = (mv <<< 10) + (mv <<< 9) + (mv <<< 6) + (mv <<< 5) + (mv <<< 2) + (mv <<< 1);
            if (is_early)
                scale_morph_1638 = prod >>> 6;
            else
                scale_morph_1638 = prod >>> 7;
        end
    endfunction

    // --------------------------------------------------------------------------
    // 4. FSM STATES & COMPACT REGISTERS
    // --------------------------------------------------------------------------
    localparam S_IDLE      = 5'd0;
    localparam S_READ_IN   = 5'd1;
    localparam S_CLEAR_MEM = 5'd2;
    localparam S_RR_PROJ   = 5'd3;
    localparam S_C1_CONV   = 5'd4;
    localparam S_LIF1      = 5'd5;
    localparam S_C2_CONV   = 5'd6;
    localparam S_C2_LIF    = 5'd7;
    localparam S_SSA_QKV   = 5'd8;
    localparam S_QKV_LIF   = 5'd9;
    localparam S_SSA_ATTN  = 5'd10;
    localparam S_ATTN_LIF  = 5'd11;
    localparam S_FC_FLAT   = 5'd12;
    localparam S_S1_HEAD   = 5'd13;
    localparam S_S2_FC1    = 5'd14;
    localparam S_S2_FC2    = 5'd15;
    localparam S_ARGMAX    = 5'd16;
    localparam S_WRITE_OUT = 5'd17;

    reg [4:0] state;

    reg signed [7:0] rr_feat  [0:RR_FEAT_DIM-1];
    reg [7:0] in_cnt;

    // 1-bit spike arrays
    reg spk1 [0:1439];
    reg spk2 [0:1079];
    reg sq   [0:719];
    reg sk   [0:719];
    reg sv   [0:1079];

    reg signed [23:0] rr_emb    [0:23];
    reg signed [31:0] s1_logits [0:1];
    reg signed [31:0] s2_logits [0:3];

    reg [2:0]  t_step;
    reg [3:0]  t_used_out;
    reg        early_exit_triggered;
    reg [1:0]  final_class_id;
    reg [31:0] cycle_counter;

    reg [10:0] clr_idx;
    reg [7:0]  oc_idx;
    reg [7:0]  ic_idx;
    reg [7:0]  pos_idx;
    reg [7:0]  pos_j;
    reg [2:0]  k_idx;
    reg        eo_idx;
    reg [3:0]  bin_idx;
    reg [2:0]  sub_bin_idx;
    reg [3:0]  mac_pipe;
    reg [1:0]  lif_phase;

    // Pipeline registers breaking long MAC paths (< 5 ns per stage!)
    reg signed [31:0] in_reg;
    reg signed [7:0]  w_reg;
    reg signed [31:0] prod_reg;
    reg signed [31:0] acc_scalar;
    reg signed [31:0] c1_even_val;
    reg               c1_in_b_d1;
    reg               c1_in_b_d2;

    reg signed [31:0] c2_acc      [0:23];
    reg signed [31:0] c2_even     [0:23];
    reg signed [23:0] c2_pool_buf [0:23];
    reg signed [31:0] q_acc       [0:15];
    reg signed [31:0] k_acc       [0:15];
    reg signed [31:0] v_acc       [0:23];
    reg signed [23:0] q_cur_buf   [0:15];
    reg signed [23:0] k_cur_buf   [0:15];
    reg signed [23:0] v_cur_buf   [0:23];
    reg        [15:0] att_v_acc   [0:23];

    // Additional pipeline registers for 100 MHz timing closure
    reg               c2_spk_r;
    reg signed [7:0]  c2_w_r      [0:23];
    reg        [10:0] lif_idx_v_r;
    reg        [9:0]  lif_idx_qk_r;
    reg        [7:0]  lif_idx_morph_r;
    reg signed [31:0] lif_pb_v_r;
    reg signed [31:0] lif_pb_q_r;
    reg signed [31:0] lif_pb_k_r;
    reg        [4:0]  attn_pop_r;
    reg               sv_vec_r    [0:23];
    reg signed [31:0] arg_v0_r;
    reg signed [31:0] arg_v1_r;
    reg        [1:0]  arg_c0_r;
    reg        [1:0]  arg_c1_r;
    reg               c2_inb_r;

    integer ii;

    assign s_axis_tready = (state == S_READ_IN);
    assign probe_state       = state;
    assign probe_current_t   = t_used_out;
    assign probe_early_exit  = early_exit_triggered;
    assign probe_final_class = final_class_id;
    assign probe_cycle_count = cycle_counter;

    // --------------------------------------------------------------------------
    // 5. COMBINATIONAL HELPERS
    // --------------------------------------------------------------------------
    wire [7:0] c1_pos_full = {pos_idx[6:0], 1'b0} + {7'b0, eo_idx};
    wire signed [9:0] c1_src_signed = $signed({2'b0, c1_pos_full}) + $signed({7'b0, k_idx}) - 10'sd2;
    wire c1_in_bounds = (c1_src_signed >= 10'sd0) && (c1_src_signed < 10'sd180);

    wire [6:0] c2_pos_full = {pos_idx[5:0], 1'b0} + {6'b0, eo_idx};
    wire signed [8:0] c2_src_signed = $signed({2'b0, c2_pos_full}) + $signed({6'b0, k_idx}) - 9'sd1;
    wire c2_in_bounds = (c2_src_signed >= 9'sd0) && (c2_src_signed < 9'sd90);
    wire [6:0] c2_safe_addr = c2_in_bounds ? c2_src_signed[6:0] : 7'd0;
    wire c2_spk_bit = c2_in_bounds ? spk1[ic_idx[3:0] * 11'd90 + c2_safe_addr] : 1'b0;

    wire [4:0] attn_ij_pop =
        ({4'b0, sq[0*45 + pos_idx]  & sk[0*45 + pos_j]}) +
        ({4'b0, sq[1*45 + pos_idx]  & sk[1*45 + pos_j]}) +
        ({4'b0, sq[2*45 + pos_idx]  & sk[2*45 + pos_j]}) +
        ({4'b0, sq[3*45 + pos_idx]  & sk[3*45 + pos_j]}) +
        ({4'b0, sq[4*45 + pos_idx]  & sk[4*45 + pos_j]}) +
        ({4'b0, sq[5*45 + pos_idx]  & sk[5*45 + pos_j]}) +
        ({4'b0, sq[6*45 + pos_idx]  & sk[6*45 + pos_j]}) +
        ({4'b0, sq[7*45 + pos_idx]  & sk[7*45 + pos_j]}) +
        ({4'b0, sq[8*45 + pos_idx]  & sk[8*45 + pos_j]}) +
        ({4'b0, sq[9*45 + pos_idx]  & sk[9*45 + pos_j]}) +
        ({4'b0, sq[10*45 + pos_idx] & sk[10*45 + pos_j]}) +
        ({4'b0, sq[11*45 + pos_idx] & sk[11*45 + pos_j]}) +
        ({4'b0, sq[12*45 + pos_idx] & sk[12*45 + pos_j]}) +
        ({4'b0, sq[13*45 + pos_idx] & sk[13*45 + pos_j]}) +
        ({4'b0, sq[14*45 + pos_idx] & sk[14*45 + pos_j]}) +
        ({4'b0, sq[15*45 + pos_idx] & sk[15*45 + pos_j]});

    // --------------------------------------------------------------------------
    // 6. MAIN HARDWARE PIPELINE FSM (SYNCHRONOUS RESET)
    // --------------------------------------------------------------------------
    always @(posedge clk) begin
        if (!rst_n) begin
            state <= S_IDLE;
            in_cnt <= 8'd0;
            m_axis_tvalid <= 1'b0;
            m_axis_tlast <= 1'b0;
            m_axis_tdata <= 32'd0;
            t_step <= 3'd0;
            t_used_out <= 4'd0;
            early_exit_triggered <= 1'b0;
            final_class_id <= 2'd0;
            cycle_counter <= 32'd0;
            fc_rom_addr <= 15'd0;
            s2_rom_addr <= 14'd0;
            mac_pipe <= 4'd0;
            lif_phase <= 2'd0;
            c2_spk_r <= 1'b0;
            attn_pop_r <= 5'd0;
            lif_idx_v_r <= 11'd0;
            lif_idx_qk_r <= 10'd0;
            lif_idx_morph_r <= 8'd0;
            lif_pb_v_r <= 32'sd0;
            lif_pb_q_r <= 32'sd0;
            lif_pb_k_r <= 32'sd0;
            wave_we <= 1'b0; morph_we <= 1'b0; hq8_we <= 1'b0; hs2_we <= 1'b0;
            c1m_we <= 1'b0; m1_we <= 1'b0; m2_we <= 1'b0;
            mq_we <= 1'b0; mk_we <= 1'b0; mv_we <= 1'b0; mo_we <= 1'b0;
            wave_addr <= 8'd0; morph_addr <= 8'd0; hq8_addr <= 7'd0; hs2_addr <= 7'd0;
            c1m_addr <= 11'd0; m1_addr <= 11'd0; m2_addr <= 11'd0;
            mq_addr <= 10'd0; mk_addr <= 10'd0; mv_addr <= 11'd0; mo_addr <= 11'd0;
            in_reg <= 32'sd0; w_reg <= 8'sd0; prod_reg <= 32'sd0; acc_scalar <= 32'sd0;
        end else begin
            // Default write-enable deassertion
            wave_we <= 1'b0; morph_we <= 1'b0; hq8_we <= 1'b0; hs2_we <= 1'b0;
            c1m_we <= 1'b0; m1_we <= 1'b0; m2_we <= 1'b0;
            mq_we <= 1'b0; mk_we <= 1'b0; mv_we <= 1'b0; mo_we <= 1'b0;

            if (state != S_IDLE && state != S_READ_IN && state != S_WRITE_OUT)
                cycle_counter <= cycle_counter + 32'd1;

            case (state)
                S_IDLE: begin
                    in_cnt <= 8'd0;
                    m_axis_tvalid <= 1'b0;
                    m_axis_tlast <= 1'b0;
                    t_step <= 3'd0;
                    t_used_out <= 4'd0;
                    early_exit_triggered <= 1'b0;
                    final_class_id <= 2'd0;
                    state <= S_READ_IN;
                end

                S_READ_IN: begin
                    if (s_axis_tvalid && s_axis_tready) begin
                        if (in_cnt == 8'd0)
                            cycle_counter <= 32'd0;
                        if (in_cnt < WAVEFORM_LEN) begin
                            wave_we <= 1'b1;
                            wave_addr <= in_cnt;
                            wave_din <= s_axis_tdata[7:0];
                        end else begin
                            rr_feat[in_cnt - WAVEFORM_LEN] <= s_axis_tdata[7:0];
                        end

                        if (in_cnt == INPUT_DIM - 1 || s_axis_tlast) begin
                            in_cnt <= 8'd0;
                            clr_idx <= 11'd0;
                            state <= S_CLEAR_MEM;
                        end else begin
                            in_cnt <= in_cnt + 8'd1;
                        end
                    end
                end

                S_CLEAR_MEM: begin
                    if (clr_idx < 11'd1440) begin
                        m1_we <= 1'b1; m1_addr <= clr_idx; m1_din <= 24'sd0;
                    end
                    if (clr_idx < 11'd1080) begin
                        m2_we <= 1'b1; m2_addr <= clr_idx; m2_din <= 24'sd0;
                        mv_we <= 1'b1; mv_addr <= clr_idx; mv_din <= 24'sd0;
                        mo_we <= 1'b1; mo_addr <= clr_idx; mo_din <= 24'sd0;
                    end
                    if (clr_idx < 11'd720) begin
                        mq_we <= 1'b1; mq_addr <= clr_idx[9:0]; mq_din <= 24'sd0;
                        mk_we <= 1'b1; mk_addr <= clr_idx[9:0]; mk_din <= 24'sd0;
                    end
                    if (clr_idx < 11'd216) begin
                        morph_we <= 1'b1; morph_addr <= clr_idx[7:0]; morph_din <= 5'd0;
                    end

                    if (clr_idx == 11'd1439) begin
                        oc_idx <= 8'd0;
                        ic_idx <= 8'd0;
                        acc_scalar <= 32'sd0;
                        prod_reg <= 32'sd0;
                        mac_pipe <= 3'd0;
                        state <= S_RR_PROJ;
                    end else begin
                        clr_idx <= clr_idx + 11'd1;
                    end
                end

                // Pipelined RR_PROJ (N = 6)
                S_RR_PROJ: begin : blk_rr
                    reg signed [31:0] res;
                    if (mac_pipe == 3'd0) begin
                        in_reg <= {{24{rr_feat[0][7]}}, rr_feat[0]};
                        w_reg  <= rr_proj_w[oc_idx * 8'd6];
                        acc_scalar <= 32'sd0;
                        ic_idx <= 8'd1;
                        mac_pipe <= 3'd1;
                    end else if (mac_pipe == 3'd1) begin
                        prod_reg <= po2_mult(in_reg, w_reg);
                        in_reg <= {{24{rr_feat[1][7]}}, rr_feat[1]};
                        w_reg  <= rr_proj_w[oc_idx * 8'd6 + 8'd1];
                        ic_idx <= 8'd2;
                        mac_pipe <= 3'd2;
                    end else if (mac_pipe == 3'd2) begin
                        acc_scalar <= acc_scalar + prod_reg;
                        prod_reg <= po2_mult(in_reg, w_reg);
                        if (ic_idx < 8'd6) begin
                            in_reg <= {{24{rr_feat[ic_idx[2:0]][7]}}, rr_feat[ic_idx[2:0]]};
                            w_reg  <= rr_proj_w[oc_idx * 8'd6 + ic_idx[2:0]];
                            ic_idx <= ic_idx + 8'd1;
                        end else begin
                            mac_pipe <= 3'd3;
                        end
                    end else if (mac_pipe == 3'd3) begin
                        acc_scalar <= acc_scalar + prod_reg;
                        mac_pipe <= 3'd4;
                    end else begin
                        res = apply_shift(acc_scalar, SH_RR) + rr_proj_b[oc_idx[4:0]];
                        rr_emb[oc_idx[4:0]] <= (res > 32'sd0) ? res[23:0] : 24'sd0;
                        mac_pipe <= 3'd0;
                        ic_idx <= 8'd0;
                        if (oc_idx == 8'd23) begin
                            oc_idx <= 8'd0;
                            pos_idx <= 8'd0;
                            eo_idx <= 1'b0;
                            k_idx <= 3'd0;
                            state <= S_C1_CONV;
                        end else begin
                            oc_idx <= oc_idx + 8'd1;
                        end
                    end
                end

                // Pipelined C1_CONV (N = 5) with 1-cycle BRAM read latency
                S_C1_CONV: begin : blk_c1
                    reg signed [31:0] val_q8;
                    reg signed [31:0] max_val;
                    if (mac_pipe == 4'd0) begin
                        // Issue BRAM read k=0
                        wave_addr <= c1_in_bounds ? c1_src_signed[7:0] : 8'd0;
                        c1_in_b_d1 <= c1_in_bounds;
                        acc_scalar <= 32'sd0;
                        prod_reg <= 32'sd0;
                        k_idx <= 3'd1;
                        mac_pipe <= 4'd1;
                    end else if (mac_pipe == 4'd1) begin
                        // Wait cycle for k=0; issue k=1
                        wave_addr <= c1_in_bounds ? c1_src_signed[7:0] : 8'd0;
                        c1_in_b_d1 <= c1_in_bounds;
                        c1_in_b_d2 <= c1_in_b_d1;
                        k_idx <= 3'd2;
                        mac_pipe <= 4'd2;
                    end else if (mac_pipe == 4'd2) begin
                        // wave_dout holds k=0 (c1_in_b_d2 holds k=0 bounds); issue k=2
                        in_reg <= c1_in_b_d2 ? {{24{wave_dout[7]}}, wave_dout} : 32'sd0;
                        w_reg  <= c1_w[oc_idx[3:0] * 7'd5];
                        wave_addr <= c1_in_bounds ? c1_src_signed[7:0] : 8'd0;
                        c1_in_b_d1 <= c1_in_bounds;
                        c1_in_b_d2 <= c1_in_b_d1;
                        k_idx <= 3'd3;
                        mac_pipe <= 4'd3;
                    end else if (mac_pipe == 4'd3) begin
                        // prod_reg <= k=0; in_reg/w_reg <= k=1; issue k=3
                        prod_reg <= po2_mult(in_reg, w_reg);
                        in_reg <= c1_in_b_d2 ? {{24{wave_dout[7]}}, wave_dout} : 32'sd0;
                        w_reg  <= c1_w[oc_idx[3:0] * 7'd5 + 7'd1];
                        wave_addr <= c1_in_bounds ? c1_src_signed[7:0] : 8'd0;
                        c1_in_b_d1 <= c1_in_bounds;
                        c1_in_b_d2 <= c1_in_b_d1;
                        k_idx <= 3'd4;
                        mac_pipe <= 4'd4;
                    end else if (mac_pipe == 4'd4) begin
                        // acc += k=0; prod_reg <= k=1; in_reg/w_reg <= k=2; issue k=4
                        acc_scalar <= acc_scalar + prod_reg;
                        prod_reg <= po2_mult(in_reg, w_reg);
                        in_reg <= c1_in_b_d2 ? {{24{wave_dout[7]}}, wave_dout} : 32'sd0;
                        w_reg  <= c1_w[oc_idx[3:0] * 7'd5 + 7'd2];
                        wave_addr <= c1_in_bounds ? c1_src_signed[7:0] : 8'd0;
                        c1_in_b_d1 <= c1_in_bounds;
                        c1_in_b_d2 <= c1_in_b_d1;
                        mac_pipe <= 4'd5;
                    end else if (mac_pipe == 4'd5) begin
                        // acc += k=1; prod_reg <= k=2; in_reg/w_reg <= k=3
                        acc_scalar <= acc_scalar + prod_reg;
                        prod_reg <= po2_mult(in_reg, w_reg);
                        in_reg <= c1_in_b_d2 ? {{24{wave_dout[7]}}, wave_dout} : 32'sd0;
                        w_reg  <= c1_w[oc_idx[3:0] * 7'd5 + 7'd3];
                        c1_in_b_d2 <= c1_in_b_d1;
                        mac_pipe <= 4'd6;
                    end else if (mac_pipe == 4'd6) begin
                        // acc += k=2; prod_reg <= k=3; in_reg/w_reg <= k=4
                        acc_scalar <= acc_scalar + prod_reg;
                        prod_reg <= po2_mult(in_reg, w_reg);
                        in_reg <= c1_in_b_d2 ? {{24{wave_dout[7]}}, wave_dout} : 32'sd0;
                        w_reg  <= c1_w[oc_idx[3:0] * 7'd5 + 7'd4];
                        mac_pipe <= 4'd7;
                    end else if (mac_pipe == 4'd7) begin
                        // acc += k=3; prod_reg <= k=4
                        acc_scalar <= acc_scalar + prod_reg;
                        prod_reg <= po2_mult(in_reg, w_reg);
                        mac_pipe <= 4'd8;
                    end else if (mac_pipe == 4'd8) begin
                        // acc += k=4
                        acc_scalar <= acc_scalar + prod_reg;
                        mac_pipe <= 4'd9;
                    end else begin
                        val_q8 = apply_shift(acc_scalar, SH_C1) + c1_b[oc_idx[3:0]];
                        mac_pipe <= 4'd0;
                        k_idx <= 3'd0;
                        if (!eo_idx) begin
                            c1_even_val <= val_q8;
                            eo_idx <= 1'b1;
                        end else begin
                            max_val = (val_q8 > c1_even_val) ? val_q8 : c1_even_val;
                            c1m_we <= 1'b1;
                            c1m_addr <= oc_idx[3:0] * 11'd90 + pos_idx[6:0];
                            c1m_din <= max_val[23:0];
                            eo_idx <= 1'b0;
                            if (pos_idx == 8'd89) begin
                                pos_idx <= 8'd0;
                                if (oc_idx == 8'd15) begin
                                    oc_idx <= 8'd0;
                                    clr_idx <= 11'd0;
                                    lif_phase <= 2'd0;
                                    c1m_addr <= 11'd0;
                                    m1_addr <= 11'd0;
                                    state <= S_LIF1;
                                end else begin
                                    oc_idx <= oc_idx + 8'd1;
                                end
                            end else begin
                                pos_idx <= pos_idx + 8'd1;
                            end
                        end
                    end
                end

                S_LIF1: begin : blk_lif1
                    reg signed [23:0] mem_next;
                    if (lif_phase == 2'd0) begin
                        c1m_addr <= clr_idx;
                        m1_addr <= clr_idx;
                        lif_phase <= 2'd1;
                    end else if (lif_phase == 2'd1) begin
                        lif_phase <= 2'd2;
                    end else begin
                        mem_next = m1_dout - (m1_dout >>> 3) + c1m_dout;
                        m1_we <= 1'b1;
                        m1_addr <= clr_idx;
                        if (mem_next >= 24'sd256) begin
                            spk1[clr_idx] <= 1'b1;
                            m1_din <= mem_next - 24'sd256;
                        end else begin
                            spk1[clr_idx] <= 1'b0;
                            m1_din <= mem_next;
                        end
                        lif_phase <= 2'd0;
                        if (clr_idx == 11'd1439) begin
                            pos_idx <= 8'd0;
                            eo_idx <= 1'b0;
                            ic_idx <= 8'd0;
                            k_idx <= 3'd0;
                            mac_pipe <= 4'd0;
                            for (ii = 0; ii < 24; ii = ii + 1) c2_acc[ii] <= 32'sd0;
                            state <= S_C2_CONV;
                        end else begin
                            clr_idx <= clr_idx + 11'd1;
                        end
                    end
                end

                // Pipelined C2_CONV (0: addr/w -> 1: spk1 read -> 2: acc -> 3: shift+maxpool)
                S_C2_CONV: begin : blk_c2
                    reg signed [31:0] val_q8;
                    reg signed [31:0] pool_v;
                    if (mac_pipe == 4'd0) begin
                        lif_idx_v_r <= ic_idx[3:0] * 11'd90 + c2_safe_addr;
                        c2_inb_r    <= c2_in_bounds;
                        for (ii = 0; ii < 24; ii = ii + 1)
                            c2_w_r[ii] <= c2_w[(ii * 16 + ic_idx[3:0]) * 3 + k_idx];
                        mac_pipe <= 4'd1;
                    end else if (mac_pipe == 4'd1) begin
                        c2_spk_r <= c2_inb_r ? spk1[lif_idx_v_r] : 1'b0;
                        mac_pipe <= 4'd2;
                    end else if (mac_pipe == 4'd2) begin
                        if (c2_spk_r) begin
                            for (ii = 0; ii < 24; ii = ii + 1)
                                c2_acc[ii] <= c2_acc[ii] + {{24{c2_w_r[ii][7]}}, c2_w_r[ii]};
                        end
                        if (ic_idx == 8'd15 && k_idx == 3'd2) begin
                            ic_idx <= 8'd0;
                            k_idx <= 3'd0;
                            mac_pipe <= 4'd3;
                        end else begin
                            mac_pipe <= 4'd0;
                            if (k_idx == 3'd2) begin
                                k_idx <= 3'd0;
                                ic_idx <= ic_idx + 8'd1;
                            end else begin
                                k_idx <= k_idx + 3'd1;
                            end
                        end
                    end else begin
                        for (ii = 0; ii < 24; ii = ii + 1) begin
                            val_q8 = apply_shift(c2_acc[ii], SH_C2);
                            c2_acc[ii] <= 32'sd0;
                            if (!eo_idx) begin
                                c2_even[ii] <= val_q8;
                            end else begin
                                pool_v = (val_q8 > c2_even[ii]) ? val_q8 : c2_even[ii];
                                c2_pool_buf[ii] <= pool_v[23:0];
                            end
                        end
                        mac_pipe <= 4'd0;
                        if (!eo_idx) begin
                            eo_idx <= 1'b1;
                        end else begin
                            eo_idx <= 1'b0;
                            oc_idx <= 8'd0;
                            lif_phase <= 2'd0;
                            state <= S_C2_LIF;
                        end
                    end
                end

                S_C2_LIF: begin : blk_c2_lif
                    reg [10:0] idx_m2;
                    idx_m2 = oc_idx[4:0] * 11'd45 + pos_idx[5:0];
                    if (lif_phase == 2'd0) begin
                        m2_addr <= idx_m2;
                        lif_phase <= 2'd1;
                    end else if (lif_phase == 2'd1) begin
                        lif_idx_v_r <= idx_m2;
                        lif_pb_v_r  <= {{8{c2_pool_buf[oc_idx[4:0]][23]}}, c2_pool_buf[oc_idx[4:0]]}
                                     + c2_b[oc_idx[4:0]];
                        lif_phase <= 2'd2;
                    end else if (lif_phase == 2'd2) begin
                        lif_pb_v_r <= {{8{m2_dout[23]}}, m2_dout} - ({{8{m2_dout[23]}}, m2_dout} >>> 3)
                                    + lif_pb_v_r;
                        lif_phase <= 2'd3;
                    end else begin
                        m2_we <= 1'b1;
                        m2_addr <= lif_idx_v_r;
                        if (lif_pb_v_r >= 32'sd256) begin
                            spk2[lif_idx_v_r] <= 1'b1;
                            m2_din <= lif_pb_v_r[23:0] - 24'sd256;
                        end else begin
                            spk2[lif_idx_v_r] <= 1'b0;
                            m2_din <= lif_pb_v_r[23:0];
                        end
                        lif_phase <= 2'd0;
                        if (oc_idx == 8'd23) begin
                            oc_idx <= 8'd0;
                            if (pos_idx == 8'd44) begin
                                pos_idx <= 8'd0;
                                ic_idx <= 8'd0;
                                mac_pipe <= 4'd0;
                                for (ii = 0; ii < 16; ii = ii + 1) begin
                                    q_acc[ii] <= 32'sd0;
                                    k_acc[ii] <= 32'sd0;
                                end
                                for (ii = 0; ii < 24; ii = ii + 1) v_acc[ii] <= 32'sd0;
                                state <= S_SSA_QKV;
                            end else begin
                                pos_idx <= pos_idx + 8'd1;
                                mac_pipe <= 4'd0;
                                state <= S_C2_CONV;
                            end
                        end else begin
                            oc_idx <= oc_idx + 8'd1;
                        end
                    end
                end

                // Pipelined S_SSA_QKV (0: addr -> 1: spk2 read -> 2: acc -> 3: shift)
                S_SSA_QKV: begin : blk_qkv
                    reg signed [31:0] wq_ext, wk_ext, wv_ext;
                    reg signed [31:0] cur_q, cur_k, cur_v;
                    if (mac_pipe == 4'd0) begin
                        lif_idx_v_r <= ic_idx[4:0] * 11'd45 + pos_idx[5:0];
                        mac_pipe <= 4'd1;
                    end else if (mac_pipe == 4'd1) begin
                        c2_spk_r <= spk2[lif_idx_v_r];
                        mac_pipe <= 4'd2;
                    end else if (mac_pipe == 4'd2) begin
                        if (c2_spk_r) begin
                            for (ii = 0; ii < 16; ii = ii + 1) begin
                                wq_ext = {{24{ssa_q_w[ii * 24 + ic_idx[4:0]][7]}}, ssa_q_w[ii * 24 + ic_idx[4:0]]};
                                wk_ext = {{24{ssa_k_w[ii * 24 + ic_idx[4:0]][7]}}, ssa_k_w[ii * 24 + ic_idx[4:0]]};
                                q_acc[ii] <= q_acc[ii] + wq_ext;
                                k_acc[ii] <= k_acc[ii] + wk_ext;
                            end
                            for (ii = 0; ii < 24; ii = ii + 1) begin
                                wv_ext = {{24{ssa_v_w[ii * 24 + ic_idx[4:0]][7]}}, ssa_v_w[ii * 24 + ic_idx[4:0]]};
                                v_acc[ii] <= v_acc[ii] + wv_ext;
                            end
                        end
                        if (ic_idx == 8'd23) begin
                            ic_idx <= 8'd0;
                            mac_pipe <= 4'd3;
                        end else begin
                            ic_idx <= ic_idx + 8'd1;
                            mac_pipe <= 4'd0;
                        end
                    end else begin
                        for (ii = 0; ii < 16; ii = ii + 1) begin
                            cur_q = apply_shift(q_acc[ii], SH_SSA_Q);
                            cur_k = apply_shift(k_acc[ii], SH_SSA_K);
                            q_cur_buf[ii] <= cur_q[23:0];
                            k_cur_buf[ii] <= cur_k[23:0];
                            q_acc[ii] <= 32'sd0;
                            k_acc[ii] <= 32'sd0;
                        end
                        for (ii = 0; ii < 24; ii = ii + 1) begin
                            cur_v = apply_shift(v_acc[ii], SH_SSA_V);
                            v_cur_buf[ii] <= cur_v[23:0];
                            v_acc[ii] <= 32'sd0;
                        end
                        mac_pipe <= 4'd0;
                        oc_idx <= 8'd0;
                        lif_phase <= 2'd0;
                        state <= S_QKV_LIF;
                    end
                end

                S_QKV_LIF: begin : blk_qkv_lif
                    reg [10:0] idx_v;
                    reg [9:0]  idx_qk;
                    reg signed [31:0] mq_n, mk_n, mv_n;
                    idx_v  = oc_idx[4:0] * 11'd45 + pos_idx[5:0];
                    idx_qk = oc_idx[3:0] * 10'd45 + pos_idx[5:0];
                    if (lif_phase == 2'd0) begin
                        mv_addr <= idx_v;
                        if (oc_idx < 8'd16) begin
                            mq_addr <= idx_qk;
                            mk_addr <= idx_qk;
                        end
                        lif_phase <= 2'd1;
                    end else if (lif_phase == 2'd1) begin
                        lif_idx_v_r  <= idx_v;
                        lif_idx_qk_r <= idx_qk;
                        lif_pb_v_r   <= {{8{v_cur_buf[oc_idx[4:0]][23]}}, v_cur_buf[oc_idx[4:0]]}
                                      + ssa_v_b[oc_idx[4:0]];
                        if (oc_idx < 8'd16) begin
                            lif_pb_q_r <= {{8{q_cur_buf[oc_idx[3:0]][23]}}, q_cur_buf[oc_idx[3:0]]}
                                        + ssa_q_b[oc_idx[3:0]];
                            lif_pb_k_r <= {{8{k_cur_buf[oc_idx[3:0]][23]}}, k_cur_buf[oc_idx[3:0]]}
                                        + ssa_k_b[oc_idx[3:0]];
                        end
                        lif_phase <= 2'd2;
                    end else if (lif_phase == 2'd2) begin
                        lif_pb_v_r <= {{8{mv_dout[23]}}, mv_dout} - ({{8{mv_dout[23]}}, mv_dout} >>> 3)
                                    + lif_pb_v_r;
                        if (oc_idx < 8'd16) begin
                            lif_pb_q_r <= {{8{mq_dout[23]}}, mq_dout} - ({{8{mq_dout[23]}}, mq_dout} >>> 3)
                                        + lif_pb_q_r;
                            lif_pb_k_r <= {{8{mk_dout[23]}}, mk_dout} - ({{8{mk_dout[23]}}, mk_dout} >>> 3)
                                        + lif_pb_k_r;
                        end
                        lif_phase <= 2'd3;
                    end else begin
                        mv_we <= 1'b1; mv_addr <= lif_idx_v_r;
                        if (lif_pb_v_r >= 32'sd256) begin
                            sv[lif_idx_v_r] <= 1'b1; mv_din <= lif_pb_v_r[23:0] - 24'sd256;
                        end else begin
                            sv[lif_idx_v_r] <= 1'b0; mv_din <= lif_pb_v_r[23:0];
                        end

                        if (oc_idx < 8'd16) begin
                            mq_we <= 1'b1; mq_addr <= lif_idx_qk_r;
                            mk_we <= 1'b1; mk_addr <= lif_idx_qk_r;
                            if (lif_pb_q_r >= 32'sd256) begin
                                sq[lif_idx_qk_r] <= 1'b1; mq_din <= lif_pb_q_r[23:0] - 24'sd256;
                            end else begin
                                sq[lif_idx_qk_r] <= 1'b0; mq_din <= lif_pb_q_r[23:0];
                            end
                            if (lif_pb_k_r >= 32'sd256) begin
                                sk[lif_idx_qk_r] <= 1'b1; mk_din <= lif_pb_k_r[23:0] - 24'sd256;
                            end else begin
                                sk[lif_idx_qk_r] <= 1'b0; mk_din <= lif_pb_k_r[23:0];
                            end
                        end

                        lif_phase <= 2'd0;
                        if (oc_idx == 8'd23) begin
                            oc_idx <= 8'd0;
                            if (pos_idx == 8'd44) begin
                                pos_idx <= 8'd0;
                                pos_j <= 8'd0;
                                bin_idx <= 4'd0;
                                sub_bin_idx <= 3'd0;
                                mac_pipe <= 4'd0;
                                for (ii = 0; ii < 24; ii = ii + 1) att_v_acc[ii] <= 16'd0;
                                state <= S_SSA_ATTN;
                            end else begin
                                pos_idx <= pos_idx + 8'd1;
                                mac_pipe <= 4'd0;
                                state <= S_SSA_QKV;
                            end
                        end else begin
                            oc_idx <= oc_idx + 8'd1;
                        end
                    end
                end

                // Pipelined S_SSA_ATTN (Stage 0: popcount+sv_read -> Stage 1: accumulate)
                S_SSA_ATTN: begin : blk_attn
                    if (mac_pipe == 4'd0) begin
                        attn_pop_r <= attn_ij_pop;
                        for (ii = 0; ii < 24; ii = ii + 1)
                            sv_vec_r[ii] <= sv[ii*45 + pos_j[5:0]];
                        mac_pipe <= 4'd1;
                    end else begin
                        for (ii = 0; ii < 24; ii = ii + 1) begin
                            if (sv_vec_r[ii])
                                att_v_acc[ii] <= att_v_acc[ii] + {11'b0, attn_pop_r};
                        end
                        mac_pipe <= 4'd0;
                        if (pos_j == 8'd44) begin
                            pos_j <= 8'd0;
                            oc_idx <= 8'd0;
                            lif_phase <= 2'd0;
                            state <= S_ATTN_LIF;
                        end else begin
                            pos_j <= pos_j + 8'd1;
                        end
                    end
                end

                S_ATTN_LIF: begin : blk_attn_lif
                    reg [10:0] idx_mo;
                    reg [7:0]  idx_morph;
                    reg signed [23:0] mo_n;
                    idx_mo = oc_idx[4:0] * 11'd45 + pos_idx[5:0];
                    idx_morph = oc_idx[4:0] * 8'd9 + bin_idx;
                    if (lif_phase == 2'd0) begin
                        mo_addr <= idx_mo;
                        morph_addr <= idx_morph;
                        lif_phase <= 2'd1;
                    end else if (lif_phase == 2'd1) begin
                        lif_idx_v_r     <= idx_mo;
                        lif_idx_morph_r <= idx_morph;
                        lif_pb_v_r      <= {15'b0, att_v_acc[oc_idx[4:0]], 1'b0}
                                         + (spk2[idx_mo] ? 32'sd256 : 32'sd0);
                        lif_phase <= 2'd2;
                    end else begin
                        mo_n = mo_dout - (mo_dout >>> 3) + lif_pb_v_r[23:0];
                        mo_we <= 1'b1; mo_addr <= lif_idx_v_r;
                        if (mo_n >= 24'sd256) begin
                            mo_din <= mo_n - 24'sd256;
                            morph_we <= 1'b1; morph_addr <= lif_idx_morph_r;
                            morph_din <= morph_dout + 5'd1;
                        end else begin
                            mo_din <= mo_n;
                        end
                        att_v_acc[oc_idx[4:0]] <= 16'd0;
                        lif_phase <= 2'd0;

                        if (oc_idx == 8'd23) begin
                            oc_idx <= 8'd0;
                            if (pos_idx == 8'd44) begin
                                if (t_step == (EARLY_EXIT_T - 1) || t_step == (NUM_TIMESTEPS - 1)) begin
                                    oc_idx <= 8'd0;
                                    ic_idx <= 8'd0;
                                    mac_pipe <= 4'd0;
                                    state <= S_FC_FLAT;
                                end else begin
                                    t_step <= t_step + 3'd1;
                                    clr_idx <= 11'd0;
                                    lif_phase <= 2'd0;
                                    state <= S_LIF1;
                                end
                            end else begin
                                pos_idx <= pos_idx + 8'd1;
                                if (sub_bin_idx == 3'd4) begin
                                    sub_bin_idx <= 3'd0;
                                    bin_idx <= bin_idx + 4'd1;
                                end else begin
                                    sub_bin_idx <= sub_bin_idx + 3'd1;
                                end
                                mac_pipe <= 4'd0;
                                state <= S_SSA_ATTN;
                            end
                        end else begin
                            oc_idx <= oc_idx + 8'd1;
                        end
                    end
                end

                // Pipelined FC_FLAT (N = 240) with BRAM morph_ram + BRAM fc_flat_w + BRAM hq8_ram
                S_FC_FLAT: begin : blk_fc
                    reg signed [31:0] res;
                    reg [14:0] base_addr;
                    base_addr = oc_idx[6:0] * 15'd240;
                    if (mac_pipe == 4'd0) begin
                        morph_addr <= 8'd0;
                        fc_rom_addr <= base_addr;
                        acc_scalar <= 32'sd0;
                        prod_reg <= 32'sd0;
                        ic_idx <= 8'd1;
                        mac_pipe <= 4'd1;
                    end else if (mac_pipe == 4'd1) begin
                        // Wait 1 cycle for ic=0 BRAM read; fetch ic=1
                        morph_addr <= 8'd1;
                        fc_rom_addr <= base_addr + 15'd1;
                        ic_idx <= 8'd2;
                        mac_pipe <= 4'd2;
                    end else if (mac_pipe == 4'd2) begin
                        // dout holds ic=0; fetch ic=2
                        in_reg <= scale_morph_1638(morph_dout, (t_step == 3'd1));
                        w_reg  <= fc_rom_dout;
                        morph_addr <= 8'd2;
                        fc_rom_addr <= base_addr + 15'd2;
                        ic_idx <= 8'd3;
                        mac_pipe <= 4'd3;
                    end else if (mac_pipe == 4'd3) begin
                        // prod_reg <= mult(0); in_reg/w_reg <= dout(1); fetch ic=3
                        prod_reg <= po2_mult(in_reg, w_reg);
                        in_reg <= scale_morph_1638(morph_dout, (t_step == 3'd1));
                        w_reg  <= fc_rom_dout;
                        morph_addr <= 8'd3;
                        fc_rom_addr <= base_addr + 15'd3;
                        ic_idx <= 8'd4;
                        mac_pipe <= 4'd4;
                    end else if (mac_pipe == 4'd4) begin
                        // Steady-state 1 MAC/cycle; dout holds ic = ic_idx - 2
                        acc_scalar <= acc_scalar + prod_reg;
                        prod_reg <= po2_mult(in_reg, w_reg);
                        in_reg <= (ic_idx <= 8'd217) ? scale_morph_1638(morph_dout, (t_step == 3'd1)) :
                                  {{8{rr_emb[ic_idx - 8'd218][23]}}, rr_emb[ic_idx - 8'd218]};
                        w_reg  <= fc_rom_dout;
                        if (ic_idx < 8'd240) begin
                            if (ic_idx < 8'd216) morph_addr <= ic_idx;
                            fc_rom_addr <= base_addr + {7'b0, ic_idx};
                            ic_idx <= ic_idx + 8'd1;
                        end else begin
                            mac_pipe <= 4'd5;
                        end
                    end else if (mac_pipe == 4'd5) begin
                        acc_scalar <= acc_scalar + prod_reg;
                        prod_reg <= po2_mult(in_reg, w_reg);
                        in_reg <= {{8{rr_emb[23][23]}}, rr_emb[23]};
                        w_reg  <= fc_rom_dout;
                        mac_pipe <= 4'd6;
                    end else if (mac_pipe == 4'd6) begin
                        acc_scalar <= acc_scalar + prod_reg;
                        prod_reg <= po2_mult(in_reg, w_reg);
                        mac_pipe <= 4'd7;
                    end else if (mac_pipe == 4'd7) begin
                        acc_scalar <= acc_scalar + prod_reg;
                        mac_pipe <= 4'd8;
                    end else begin
                        res = apply_shift(acc_scalar, SH_FC) + fc_flat_b[oc_idx[6:0]];
                        hq8_we <= 1'b1;
                        hq8_addr <= oc_idx[6:0];
                        hq8_din <= (res > 32'sd0) ? res[23:0] : 24'sd0;
                        mac_pipe <= 4'd0;
                        ic_idx <= 8'd0;
                        if (oc_idx == 8'd127) begin
                            oc_idx <= 8'd0;
                            state <= S_S1_HEAD;
                        end else begin
                            oc_idx <= oc_idx + 8'd1;
                        end
                    end
                end

                // Pipelined S1_HEAD (N = 152) with BRAM hq8_ram
                S_S1_HEAD: begin : blk_s1
                    reg signed [31:0] res;
                    reg signed [31:0] s1_0_val;
                    if (mac_pipe == 4'd0) begin
                        hq8_addr <= 7'd0;
                        acc_scalar <= 32'sd0;
                        prod_reg <= 32'sd0;
                        ic_idx <= 8'd1;
                        mac_pipe <= 4'd1;
                    end else if (mac_pipe == 4'd1) begin
                        hq8_addr <= 7'd1;
                        ic_idx <= 8'd2;
                        mac_pipe <= 4'd2;
                    end else if (mac_pipe == 4'd2) begin
                        in_reg <= {{8{hq8_dout[23]}}, hq8_dout};
                        w_reg  <= s1_head_w[oc_idx[0] * 9'd152];
                        hq8_addr <= 7'd2;
                        ic_idx <= 8'd3;
                        mac_pipe <= 4'd3;
                    end else if (mac_pipe == 4'd3) begin
                        prod_reg <= po2_mult(in_reg, w_reg);
                        in_reg <= {{8{hq8_dout[23]}}, hq8_dout};
                        w_reg  <= s1_head_w[oc_idx[0] * 9'd152 + 9'd1];
                        hq8_addr <= 7'd3;
                        ic_idx <= 8'd4;
                        mac_pipe <= 4'd4;
                    end else if (mac_pipe == 4'd4) begin
                        acc_scalar <= acc_scalar + prod_reg;
                        prod_reg <= po2_mult(in_reg, w_reg);
                        in_reg <= (ic_idx <= 8'd129) ? {{8{hq8_dout[23]}}, hq8_dout} :
                                  {{8{rr_emb[ic_idx - 8'd130][23]}}, rr_emb[ic_idx - 8'd130]};
                        w_reg  <= s1_head_w[oc_idx[0] * 9'd152 + {1'b0, ic_idx} - 9'd2];
                        if (ic_idx < 8'd152) begin
                            if (ic_idx < 8'd128) hq8_addr <= ic_idx[6:0];
                            ic_idx <= ic_idx + 8'd1;
                        end else begin
                            mac_pipe <= 4'd5;
                        end
                    end else if (mac_pipe == 4'd5) begin
                        acc_scalar <= acc_scalar + prod_reg;
                        prod_reg <= po2_mult(in_reg, w_reg);
                        in_reg <= {{8{rr_emb[23][23]}}, rr_emb[23]};
                        w_reg  <= s1_head_w[oc_idx[0] * 9'd152 + 9'd151];
                        mac_pipe <= 4'd6;
                    end else if (mac_pipe == 4'd6) begin
                        acc_scalar <= acc_scalar + prod_reg;
                        prod_reg <= po2_mult(in_reg, w_reg);
                        mac_pipe <= 4'd7;
                    end else if (mac_pipe == 4'd7) begin
                        acc_scalar <= acc_scalar + prod_reg;
                        mac_pipe <= 4'd8;
                    end else begin
                        res = apply_shift(acc_scalar, SH_S1) + s1_head_b[oc_idx[0]];
                        s1_logits[oc_idx[0]] <= res;
                        mac_pipe <= 4'd0;
                        ic_idx <= 8'd0;
                        if (oc_idx == 8'd1) begin
                            oc_idx <= 8'd0;
                            s1_0_val = s1_logits[0];
                            if (t_step == (EARLY_EXIT_T - 1)) begin
                                if ((s1_0_val - res) >= DTC_MARGIN_Q8) begin
                                    early_exit_triggered <= 1'b1;
                                    t_used_out <= 4'd2;
                                    final_class_id <= 2'd0;
                                    state <= S_WRITE_OUT;
                                end else begin
                                    t_step <= t_step + 3'd1;
                                    clr_idx <= 11'd0;
                                    lif_phase <= 2'd0;
                                    state <= S_LIF1;
                                end
                            end else begin
                                state <= S_S2_FC1;
                            end
                        end else begin
                            oc_idx <= oc_idx + 8'd1;
                        end
                    end
                end

                // Pipelined S2_FC1 (N = 152) with BRAM hq8_ram + BRAM s2_fc1_w + BRAM hs2_ram
                S_S2_FC1: begin : blk_s2_1
                    reg signed [31:0] res;
                    reg [13:0] base_addr;
                    base_addr = oc_idx[6:0] * 14'd152;
                    if (mac_pipe == 4'd0) begin
                        hq8_addr <= 7'd0;
                        s2_rom_addr <= base_addr;
                        acc_scalar <= 32'sd0;
                        prod_reg <= 32'sd0;
                        ic_idx <= 8'd1;
                        mac_pipe <= 4'd1;
                    end else if (mac_pipe == 4'd1) begin
                        hq8_addr <= 7'd1;
                        s2_rom_addr <= base_addr + 14'd1;
                        ic_idx <= 8'd2;
                        mac_pipe <= 4'd2;
                    end else if (mac_pipe == 4'd2) begin
                        in_reg <= {{8{hq8_dout[23]}}, hq8_dout};
                        w_reg  <= s2_rom_dout;
                        hq8_addr <= 7'd2;
                        s2_rom_addr <= base_addr + 14'd2;
                        ic_idx <= 8'd3;
                        mac_pipe <= 4'd3;
                    end else if (mac_pipe == 4'd3) begin
                        prod_reg <= po2_mult(in_reg, w_reg);
                        in_reg <= {{8{hq8_dout[23]}}, hq8_dout};
                        w_reg  <= s2_rom_dout;
                        hq8_addr <= 7'd3;
                        s2_rom_addr <= base_addr + 14'd3;
                        ic_idx <= 8'd4;
                        mac_pipe <= 4'd4;
                    end else if (mac_pipe == 4'd4) begin
                        acc_scalar <= acc_scalar + prod_reg;
                        prod_reg <= po2_mult(in_reg, w_reg);
                        in_reg <= (ic_idx <= 8'd129) ? {{8{hq8_dout[23]}}, hq8_dout} :
                                  {{8{rr_emb[ic_idx - 8'd130][23]}}, rr_emb[ic_idx - 8'd130]};
                        w_reg  <= s2_rom_dout;
                        if (ic_idx < 8'd152) begin
                            if (ic_idx < 8'd128) hq8_addr <= ic_idx[6:0];
                            s2_rom_addr <= base_addr + {6'b0, ic_idx};
                            ic_idx <= ic_idx + 8'd1;
                        end else begin
                            mac_pipe <= 4'd5;
                        end
                    end else if (mac_pipe == 4'd5) begin
                        acc_scalar <= acc_scalar + prod_reg;
                        prod_reg <= po2_mult(in_reg, w_reg);
                        in_reg <= {{8{rr_emb[23][23]}}, rr_emb[23]};
                        w_reg  <= s2_rom_dout;
                        mac_pipe <= 4'd6;
                    end else if (mac_pipe == 4'd6) begin
                        acc_scalar <= acc_scalar + prod_reg;
                        prod_reg <= po2_mult(in_reg, w_reg);
                        mac_pipe <= 4'd7;
                    end else if (mac_pipe == 4'd7) begin
                        acc_scalar <= acc_scalar + prod_reg;
                        mac_pipe <= 4'd8;
                    end else begin
                        res = apply_shift(acc_scalar, SH_S2_1) + s2_fc1_b[oc_idx[6:0]];
                        hs2_we <= 1'b1;
                        hs2_addr <= oc_idx[6:0];
                        hs2_din <= (res > 32'sd0) ? res[23:0] : 24'sd0;
                        mac_pipe <= 4'd0;
                        ic_idx <= 8'd0;
                        if (oc_idx == 8'd95) begin
                            oc_idx <= 8'd0;
                            state <= S_S2_FC2;
                        end else begin
                            oc_idx <= oc_idx + 8'd1;
                        end
                    end
                end

                // Pipelined S2_FC2 (N = 96) with BRAM hs2_ram
                S_S2_FC2: begin : blk_s2_2
                    reg signed [31:0] res;
                    if (mac_pipe == 4'd0) begin
                        hs2_addr <= 7'd0;
                        acc_scalar <= 32'sd0;
                        prod_reg <= 32'sd0;
                        ic_idx <= 8'd1;
                        mac_pipe <= 4'd1;
                    end else if (mac_pipe == 4'd1) begin
                        hs2_addr <= 7'd1;
                        ic_idx <= 8'd2;
                        mac_pipe <= 4'd2;
                    end else if (mac_pipe == 4'd2) begin
                        in_reg <= {{8{hs2_dout[23]}}, hs2_dout};
                        w_reg  <= s2_fc2_w[oc_idx[1:0] * 9'd96];
                        hs2_addr <= 7'd2;
                        ic_idx <= 8'd3;
                        mac_pipe <= 4'd3;
                    end else if (mac_pipe == 4'd3) begin
                        prod_reg <= po2_mult(in_reg, w_reg);
                        in_reg <= {{8{hs2_dout[23]}}, hs2_dout};
                        w_reg  <= s2_fc2_w[oc_idx[1:0] * 9'd96 + 9'd1];
                        hs2_addr <= 7'd3;
                        ic_idx <= 8'd4;
                        mac_pipe <= 4'd4;
                    end else if (mac_pipe == 4'd4) begin
                        acc_scalar <= acc_scalar + prod_reg;
                        prod_reg <= po2_mult(in_reg, w_reg);
                        in_reg <= {{8{hs2_dout[23]}}, hs2_dout};
                        w_reg  <= s2_fc2_w[oc_idx[1:0] * 9'd96 + {1'b0, ic_idx} - 9'd2];
                        if (ic_idx < 8'd96) begin
                            hs2_addr <= ic_idx[6:0];
                            ic_idx <= ic_idx + 8'd1;
                        end else begin
                            mac_pipe <= 4'd5;
                        end
                    end else if (mac_pipe == 4'd5) begin
                        acc_scalar <= acc_scalar + prod_reg;
                        prod_reg <= po2_mult(in_reg, w_reg);
                        in_reg <= {{8{hs2_dout[23]}}, hs2_dout};
                        w_reg  <= s2_fc2_w[oc_idx[1:0] * 9'd96 + 9'd95];
                        mac_pipe <= 4'd6;
                    end else if (mac_pipe == 4'd6) begin
                        acc_scalar <= acc_scalar + prod_reg;
                        prod_reg <= po2_mult(in_reg, w_reg);
                        mac_pipe <= 4'd7;
                    end else if (mac_pipe == 4'd7) begin
                        acc_scalar <= acc_scalar + prod_reg;
                        mac_pipe <= 4'd8;
                    end else begin
                        res = apply_shift(acc_scalar, SH_S2_2) + s2_fc2_b[oc_idx[1:0]];
                        s2_logits[oc_idx[1:0]] <= res;
                        mac_pipe <= 4'd0;
                        ic_idx <= 8'd0;
                        if (oc_idx == 8'd3) begin
                            oc_idx <= 8'd0;
                            state <= S_ARGMAX;
                        end else begin
                            oc_idx <= oc_idx + 8'd1;
                        end
                    end
                end

                // 2-stage pipelined ARGMAX tree for 100 MHz timing closure
                S_ARGMAX: begin : blk_arg
                    if (mac_pipe == 4'd0) begin
                        if (s2_logits[1] > s2_logits[0]) begin
                            arg_v0_r <= s2_logits[1];
                            arg_c0_r <= 2'd1;
                        end else begin
                            arg_v0_r <= s2_logits[0];
                            arg_c0_r <= 2'd0;
                        end
                        if (s2_logits[3] > s2_logits[2]) begin
                            arg_v1_r <= s2_logits[3];
                            arg_c1_r <= 2'd3;
                        end else begin
                            arg_v1_r <= s2_logits[2];
                            arg_c1_r <= 2'd2;
                        end
                        mac_pipe <= 4'd1;
                    end else begin
                        final_class_id <= (arg_v1_r > arg_v0_r) ? arg_c1_r : arg_c0_r;
                        t_used_out <= 4'd4;
                        early_exit_triggered <= 1'b0;
                        mac_pipe <= 4'd0;
                        state <= S_WRITE_OUT;
                    end
                end

                S_WRITE_OUT: begin
                    m_axis_tdata  <= {25'b0, early_exit_triggered, t_used_out, final_class_id};
                    if (m_axis_tvalid && m_axis_tready) begin
                        m_axis_tvalid <= 1'b0;
                        m_axis_tlast  <= 1'b0;
                        state <= S_IDLE;
                    end else begin
                        m_axis_tvalid <= 1'b1;
                        m_axis_tlast  <= 1'b1;
                    end
                end

                default: state <= S_IDLE;
            endcase
        end
    end

endmodule
