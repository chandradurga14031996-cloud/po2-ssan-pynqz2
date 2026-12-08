// ==============================================================================
// FINAL READY: BIT-EXACT TESTBENCH FOR SSAN_ACCELERATOR_TOP (100 REAL MIT-BIH BEATS)
// Streams 100 Q4.4 INT8 test beats (25 per class) over AXI4-Stream @ 100 MHz,
// compares every beat's hardware prediction & early-exit against Python Integer
// golden reference ('expected_outputs.hex'), and logs cycle-accurate latency.
// ==============================================================================

`timescale 1ns / 1ps

module tb_ssan_accelerator;

    localparam NUM_BEATS = 100;
    localparam BEAT_LEN  = 186;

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

    reg [7:0] test_vectors [0:(NUM_BEATS * BEAT_LEN)-1];
    reg [7:0] expected_out [0:NUM_BEATS-1];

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

    // 100 MHz Clock (10 ns period)
    initial clk = 1'b0;
    always #5 clk = ~clk;

    integer b, i;
    integer matches, mismatches;
    integer early_exit_cnt;
    integer total_cycles;
    integer fd;

    initial begin
        $readmemh("test_vectors.hex", test_vectors);
        $readmemh("expected_outputs.hex", expected_out);

        rst_n = 1'b0;
        s_axis_tdata = 32'd0;
        s_axis_tvalid = 1'b0;
        s_axis_tlast = 1'b0;
        m_axis_tready = 1'b1;

        matches = 0;
        mismatches = 0;
        early_exit_cnt = 0;
        total_cycles = 0;

        #50;
        rst_n = 1'b1;
        #20;

        fd = $fopen("xsim_beat_results.csv", "w");
        $fwrite(fd, "beat_idx,hw_packed_hex,exp_packed_hex,hw_class,exp_class,hw_timesteps,early_exit,compute_cycles,match\n");

        for (b = 0; b < NUM_BEATS; b = b + 1) begin
            // Wait until DUT ready
            while (!s_axis_tready) @(posedge clk);

            // Stream 186 input samples
            for (i = 0; i < BEAT_LEN; i = i + 1) begin
                while (!s_axis_tready) @(posedge clk);
                @(negedge clk);
                s_axis_tvalid = 1'b1;
                s_axis_tdata  = {24'b0, test_vectors[b * BEAT_LEN + i]};
                s_axis_tlast  = (i == BEAT_LEN - 1) ? 1'b1 : 1'b0;
                @(posedge clk);
            end

            @(negedge clk);
            s_axis_tvalid = 1'b0;
            s_axis_tlast  = 1'b0;

            // Wait for classification result
            while (!m_axis_tvalid) @(posedge clk);

            total_cycles = total_cycles + probe_cycle_count;
            if (probe_early_exit) early_exit_cnt = early_exit_cnt + 1;

            if (m_axis_tdata[7:0] == expected_out[b]) begin
                matches = matches + 1;
            end else begin
                mismatches = mismatches + 1;
                $display("[MISMATCH] Beat %0d: HW=0x%02X vs EXP=0x%02X", b, m_axis_tdata[7:0], expected_out[b]);
            end

            $fwrite(fd, "%0d,%02X,%02X,%0d,%0d,%0d,%0d,%0d,%0d\n",
                b, m_axis_tdata[7:0], expected_out[b],
                m_axis_tdata[1:0], expected_out[b][1:0],
                m_axis_tdata[5:2], m_axis_tdata[6],
                probe_cycle_count, (m_axis_tdata[7:0] == expected_out[b]) ? 1 : 0);
            $fflush(fd);
            if ((b + 1) % 10 == 0 || b == 0)
                $display("Beat %0d/%0d done | HW=0x%02X EXP=0x%02X | cycles=%0d | matches=%0d",
                         b + 1, NUM_BEATS, m_axis_tdata[7:0], expected_out[b], probe_cycle_count, matches);

            @(posedge clk);
        end

        $fclose(fd);

        $display("=======================================================================");
        $display("XSIM RTL VERIFICATION COMPLETE: %0d/%0d BIT-EXACT MATCHES (%0d MISMATCHES)",
                 matches, NUM_BEATS, mismatches);
        $display("Early Exits: %0d/%0d | Avg Compute Cycles: %0d (%.4f ms @ 100 MHz)",
                 early_exit_cnt, NUM_BEATS, total_cycles / NUM_BEATS, (total_cycles * 1.0 / NUM_BEATS) * 0.00001);
        $display("=======================================================================");
        $finish;
    end

endmodule
