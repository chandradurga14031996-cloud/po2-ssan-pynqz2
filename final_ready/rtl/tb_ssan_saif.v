`timescale 1ns / 1ps

module tb_ssan_saif;

    localparam TOTAL_VECTORS = 100;
    localparam SAIF_BEATS    = 2;   // 1 early-exit Normal beat (idx 0) + 1 full 4-timestep beat (idx 5)
    localparam BEAT_LEN      = 186;

    reg         clk;
    reg         rst_n;
    reg  [31:0] s_axis_tdata;
    reg         s_axis_tvalid;
    wire        s_axis_tready;
    reg         s_axis_tlast;

    wire [31:0] m_axis_tdata;
    wire        m_axis_tvalid;
    reg         m_axis_tready;
    wire        m_axis_tlast;

    wire [4:0]  probe_state;
    wire [3:0]  probe_current_t;
    wire        probe_early_exit;
    wire [1:0]  probe_final_class;
    wire [31:0] probe_cycle_count;

    reg [7:0] test_vectors [0:(TOTAL_VECTORS * BEAT_LEN)-1];
    reg [7:0] expected_out [0:TOTAL_VECTORS-1];

    ssan_accelerator_top uut (
        .clk(clk),
        .rst_n(rst_n),
        .s_axis_tdata(s_axis_tdata),
        .s_axis_tvalid(s_axis_tvalid),
        .s_axis_tready(s_axis_tready),
        .s_axis_tlast(s_axis_tlast),
        .m_axis_tdata(m_axis_tdata),
        .m_axis_tvalid(m_axis_tvalid),
        .m_axis_tready(m_axis_tready),
        .m_axis_tlast(m_axis_tlast),
        .probe_state(probe_state),
        .probe_current_t(probe_current_t),
        .probe_early_exit(probe_early_exit),
        .probe_final_class(probe_final_class),
        .probe_cycle_count(probe_cycle_count)
    );

    initial clk = 1'b0;
    always #5 clk = ~clk;

    integer b, i, matches;

    initial begin
        $readmemh("test_vectors.hex", test_vectors);
        $readmemh("expected_outputs.hex", expected_out);

        rst_n = 1'b0;
        s_axis_tdata = 32'd0;
        s_axis_tvalid = 1'b0;
        s_axis_tlast = 1'b0;
        m_axis_tready = 1'b1;
        matches = 0;

        // Wait past glbl GSR (100 ns) before releasing synchronous reset
        #150;
        rst_n = 1'b1;
        #20;

        for (b = 0; b < SAIF_BEATS; b = b + 1) begin : blk_run
            integer vec_idx;
            vec_idx = (b == 0) ? 0 : 5;
            while (!s_axis_tready) @(posedge clk);
            for (i = 0; i < BEAT_LEN; i = i + 1) begin
                while (!s_axis_tready) @(posedge clk);
                @(negedge clk);
                s_axis_tvalid = 1'b1;
                s_axis_tdata  = {24'b0, test_vectors[vec_idx * BEAT_LEN + i]};
                s_axis_tlast  = (i == BEAT_LEN - 1) ? 1'b1 : 1'b0;
                @(posedge clk);
            end
            @(negedge clk);
            s_axis_tvalid = 1'b0;
            s_axis_tlast  = 1'b0;

            while (!m_axis_tvalid) @(posedge clk);
            if (m_axis_tdata[7:0] == expected_out[vec_idx]) matches = matches + 1;
            $display("SAIF Funcsim Beat %0d/%0d (vec %0d): HW=0x%02X EXP=0x%02X cyc=%0d",
                     b + 1, SAIF_BEATS, vec_idx, m_axis_tdata[7:0], expected_out[vec_idx], probe_cycle_count);
            @(posedge clk);
        end

        $display("SAIF Funcsim Verification: %0d/%0d bit-exact matches", matches, SAIF_BEATS);
        $finish;
    end

endmodule
