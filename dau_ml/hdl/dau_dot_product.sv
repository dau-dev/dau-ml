`default_nettype none

// Dot products over one 512-bit row a beat, one row a cycle: LANES weight
// vectors of 28 signed 18-bit weights and a signed 46-bit bias, each scored
// against the row's 28 unsigned 16-bit features at bits [64 + 16*f +: 16]
// (fields 2 to 15, behind the row's key and value), every score exact in 48
// bits (dau_ml.dot_product is the golden). cfg_op picks what is written into
// field cfg_dst_field of slot 0:
//   0 SCORE   lane 0's score: a linear or logistic score, or a similarity
//             that a top-k behind the core ranks by
//   1 ARGMAX  the lane with the largest score, the lowest on ties: a
//             multiclass linear model, or the nearest centroid when lane k
//             holds 2*c_k and bias -|c_k|^2
// The core hands on slot 0, the row's quad row, with that value written and
// the other slots PAD, so the wide cores behind it see one quad row a beat; a
// row whose score (SCORE) or best score (ARGMAX) is below the threshold
// becomes a PAD beat instead, so a probability bound on a logistic score is
// one integer compare. A PAD beat passes unscored.
//
// MEMORY-BACKED: the weights, the biases and the threshold are written by a
// LOAD batch (cfg_load = 1), so a retrained model of up to LANES vectors, or
// a new threshold, is a reload, not a rebuild. The image is 32-bit entries,
// 16 a beat: the threshold (low word, then high), then for each lane its bias
// (low, high) and its 28 weights. A lane the model does not use holds zero
// weights and the bias -2**47, below every score a used lane reaches, so it
// never wins an ARGMAX. A load closes out clean; an image of the wrong number
// of beats is ERR_LOAD.
//
// Config latches on the first beat of a batch, and a batch is accepted only
// once the one before it has left, so rows never see a load or another
// batch's config. Silent on success. A SCORE written outside int32 is
// ERR_RANGE: that row and the rest of the batch are dropped, and the batch
// closes out once the rows before it have left, because a wrapped value would
// be a wrong answer.
//
// The pipeline runs free: products (stage 1), three adder levels (stages 2 to
// 4), then a registered comparison per level of the lane tree; the row enters
// a 16-deep output FIFO, and input_ready counts the rows in flight against
// it, so backpressure never stalls the pipeline and never drops a row.
module dau_dot_product #(
    parameter int LANES = 8,
    parameter int SLOTS = 4  // one row a beat; a wide lane passes its own
) (
    input  wire logic             clk,
    input  wire logic             rst,
    input  wire logic             cfg_load,       // 1 = this batch is a LOAD image, 0 = rows
    input  wire logic             cfg_op,         // 0 SCORE, 1 ARGMAX
    input  wire logic [1:0]       cfg_dst_field,  // field of slot 0 the result is written to
    input  wire logic             input_valid,
    output logic                  input_ready,
    input  wire logic [128*SLOTS-1:0] input_data,
    input  wire logic             input_last,
    output logic                  output_valid,
    input  wire logic             output_ready,
    output logic [128*SLOTS-1:0]  output_data,
    output logic                  output_last,
    output logic                  status_valid,
    input  wire logic             status_ready,
    output logic                  status_error,
    output logic [7:0]            status_error_code
);
    localparam int FEATURES = 28;
    localparam int FB = 16;       // feature bits, unsigned
    localparam int WB = 18;       // weight bits, signed
    localparam int AB = 48;       // score bits, signed
    localparam int FOFF = 64;     // bit of the first feature
    localparam int W = 128 * SLOTS;
    localparam int LV = (LANES > 1) ? $clog2(LANES) : 0;  // levels of the lane tree
    localparam int P = 1 << LV;
    localparam int IX = (LV > 0) ? LV : 1;
    localparam int M = 4 + LV;    // stage at which the row's value is ready
    localparam int FIFO_DEPTH = 16;
    localparam int FA = 4;
    localparam int PER_LANE = 2 + FEATURES;
    localparam int ENTRIES = 2 + LANES * PER_LANE;
    localparam int BEAT_ENTRIES = 16;
    localparam int EB = $clog2(ENTRIES + 1);
    localparam logic [W-1:0] PAD = {W{1'b1}};
    localparam logic [7:0] ERR_LOAD = 8'd3;
    localparam logic [7:0] ERR_RANGE = 8'd4;

    if (SLOTS != 4) begin : g_slots
        $error("dau_dot_product reads 28 features from one 512-bit row a beat: SLOTS must be 4");
    end
    if (LANES < 1 || LANES > 16) begin : g_lanes
        $error("dau_dot_product holds 1 to 16 weight vectors");
    end

    logic input_fire;
    logic output_fire;
    logic first_beat;
    logic accepted_beat;
    logic batch_open;
    logic batch_input_closed;
    logic active_op;
    logic [1:0] active_dst;
    logic [FA:0] in_flight;
    logic failed;       // a SCORE outside int32: the rest of the batch is dropped
    logic fail_closing; // the failed batch's last row is gone: close out once the FIFO drains
    logic [FA:0] wr_ptr;
    logic [FA:0] rd_ptr;
    logic fifo_empty;

    logic         valid_p [0:M];
    logic         last_p  [0:M];
    logic         pad_p   [0:M];
    /* verilator lint_off UNUSEDSIGNAL */
    logic [W-1:0] rec_p   [0:M];
    /* verilator lint_on UNUSEDSIGNAL */

    assign input_fire = input_valid && input_ready;
    assign output_fire = output_valid && output_ready;
    assign first_beat = !batch_open;

    always_ff @(posedge clk) begin
        rec_p[0] <= input_data;
        last_p[0] <= input_last;
        pad_p[0] <= (input_data == PAD);
        for (int k = 1; k <= M; k++) begin
            rec_p[k] <= rec_p[k-1];
            last_p[k] <= last_p[k-1];
            pad_p[k] <= pad_p[k-1];
        end
    end

    // the model: written by a LOAD only, which starts with no row in flight
    logic signed [WB-1:0] weight [LANES][FEATURES];
    logic signed [AB-1:0] bias [LANES];
    logic signed [AB-1:0] threshold;

    typedef enum logic [2:0] {
        S_PROBE,       // idle, or scoring rows
        S_LOAD_WRITE,  // writing the held image beat, one entry a cycle
        S_LOAD_ACCEPT, // waiting for the next image beat
        S_DRAIN_LOAD,  // over-long image: consume to input_last, then ERR_LOAD
        S_STATUS       // hold a close-out until accepted
    } state_t;

    state_t state;
    /* verilator lint_off UNUSEDSIGNAL */
    logic [W-1:0]  load_beat;
    logic [31:0]   load_entry;
    /* verilator lint_on UNUSEDSIGNAL */
    logic          load_beat_last;
    logic [3:0]    load_index;
    logic [EB-1:0] ld_entry;   // entries written so far
    logic [4:0]    ld_k;       // the entry's place in its lane: bias low, bias high, then the weights
    logic [4:0]    ld_lane;
    logic          load_we;
    logic          ld_done;
    logic [31:0]   low_word;   // the low word of a threshold or a bias, until its high word

    always_comb begin
        unique case (state)
            S_PROBE:                     input_ready = !batch_input_closed && (in_flight < (FA+1)'(FIFO_DEPTH));
            S_LOAD_ACCEPT, S_DRAIN_LOAD: input_ready = 1'b1;
            default:                     input_ready = 1'b0;
        endcase
    end

    assign accepted_beat = input_fire && (state == S_PROBE) && !(first_beat && cfg_load);
    assign load_entry = load_beat[32*load_index +: 32];
    assign ld_done = ld_entry == EB'(ENTRIES);
    assign load_we = (state == S_LOAD_WRITE) && !ld_done;

    always_ff @(posedge clk) begin
        if (load_we) begin
            low_word <= load_entry;
            if (ld_entry == EB'(1)) threshold <= {load_entry[AB-33:0], low_word};
            if (ld_entry >= EB'(2)) begin
                for (int l = 0; l < LANES; l++) begin
                    if (ld_lane == 5'(l)) begin
                        if (ld_k == 5'd1) bias[l] <= {load_entry[AB-33:0], low_word};
                        for (int f = 0; f < FEATURES; f++) begin
                            if (ld_k == 5'(f + 2)) weight[l][f] <= load_entry[WB-1:0];
                        end
                    end
                end
            end
        end
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            state <= S_PROBE;
            load_beat_last <= 1'b0;
            load_index <= '0;
            ld_entry <= '0;
            ld_k <= '0;
            ld_lane <= '0;
            status_valid <= 1'b0;
            status_error <= 1'b0;
            status_error_code <= 8'd0;
        end else begin
            case (state)
                S_PROBE: begin
                    if (input_fire && first_beat && cfg_load) begin
                        load_beat <= input_data;
                        load_beat_last <= input_last;
                        load_index <= '0;
                        ld_entry <= '0;
                        ld_k <= '0;
                        ld_lane <= '0;
                        state <= S_LOAD_WRITE;
                    end
                    if (fail_closing && fifo_empty && !output_valid) raise(ERR_RANGE);
                end
                S_LOAD_WRITE: begin
                    load_index <= load_index + 1'b1;
                    if (load_we) begin
                        ld_entry <= ld_entry + 1'b1;
                        if (ld_entry >= EB'(2)) begin
                            if (ld_k == 5'(PER_LANE - 1)) begin
                                ld_k <= '0;
                                ld_lane <= ld_lane + 1'b1;
                            end else begin
                                ld_k <= ld_k + 1'b1;
                            end
                        end
                    end
                    if (load_index == 4'(BEAT_ENTRIES - 1)) begin
                        // exact when the image ends in this beat and this beat is the last
                        if (load_beat_last) raise((ld_done || (load_we && ld_entry == EB'(ENTRIES - 1))) ? 8'd0 : ERR_LOAD);
                        else if (ld_done || (load_we && ld_entry == EB'(ENTRIES - 1))) state <= S_DRAIN_LOAD;
                        else state <= S_LOAD_ACCEPT;
                    end
                end
                S_LOAD_ACCEPT: begin
                    if (input_fire) begin
                        load_beat <= input_data;
                        load_beat_last <= input_last;
                        load_index <= '0;
                        state <= S_LOAD_WRITE;
                    end
                end
                S_DRAIN_LOAD: begin
                    if (input_fire && input_last) raise(ERR_LOAD);
                end
                S_STATUS: begin
                    if (status_ready) begin
                        status_valid <= 1'b0;
                        status_error <= 1'b0;
                        status_error_code <= 8'd0;
                        state <= S_PROBE;
                    end
                end
                default: state <= S_PROBE;
            endcase
        end
    end

    task automatic raise(input logic [7:0] code);
        begin
            status_valid <= 1'b1;
            status_error <= code != 8'd0;
            status_error_code <= code;
            state <= S_STATUS;
        end
    endtask

    // stage 1: the products, 35 bits signed
    logic signed [FB+WB:0] product [LANES][FEATURES];
    always_ff @(posedge clk) begin
        for (int l = 0; l < LANES; l++) begin
            for (int f = 0; f < FEATURES; f++) begin
                product[l][f] <= (FB+WB+1)'(signed'({1'b0, rec_p[0][FOFF + FB*f +: FB]})) * (FB+WB+1)'(weight[l][f]);
            end
        end
    end

    // stages 2 to 4: seven sums of four, two sums of those, then the bias:
    // each lane's score is level 0 of the lane tree. Stages 5 to M: the lane
    // tree, the larger of each pair (the left on ties, so the lowest lane
    // wins), with lane 0's score carried beside it. A slot past LANES holds
    // the smallest score and never wins.
    localparam logic signed [AB-1:0] LOWEST = {1'b1, {(AB-1){1'b0}}};
    logic signed [AB-1:0] quad [LANES][7];
    logic signed [AB-1:0] half [LANES][2];
    logic signed [AB-1:0] best_s [0:LV][P];
    logic [IX-1:0]        best_i [0:LV][P];
    logic signed [AB-1:0] first_s [0:LV];
    always_ff @(posedge clk) begin
        for (int l = 0; l < LANES; l++) begin
            for (int g = 0; g < 7; g++) begin
                quad[l][g] <= AB'(product[l][4*g]) + AB'(product[l][4*g+1]) + AB'(product[l][4*g+2]) + AB'(product[l][4*g+3]);
            end
            half[l][0] <= quad[l][0] + quad[l][1] + quad[l][2] + quad[l][3];
            half[l][1] <= quad[l][4] + quad[l][5] + quad[l][6];
        end
        for (int l = 0; l < LANES; l++) best_s[0][l] <= half[l][0] + half[l][1] + bias[l];
        for (int l = LANES; l < P; l++) best_s[0][l] <= LOWEST;
        for (int l = 0; l < P; l++) best_i[0][l] <= IX'(l);
        first_s[0] <= half[0][0] + half[0][1] + bias[0];
        for (int v = 1; v <= LV; v++) begin
            for (int l = 0; l < (P >> v); l++) begin
                if (best_s[v-1][2*l+1] > best_s[v-1][2*l]) begin
                    best_s[v][l] <= best_s[v-1][2*l+1];
                    best_i[v][l] <= best_i[v-1][2*l+1];
                end else begin
                    best_s[v][l] <= best_s[v-1][2*l];
                    best_i[v][l] <= best_i[v-1][2*l];
                end
            end
            first_s[v] <= first_s[v-1];
        end
    end

    // stage M: slot 0 with the value in its field, the other slots PAD; or
    // the whole beat PAD for a row below the threshold
    logic signed [AB-1:0] kept_score;
    logic [31:0] value;
    logic keep;
    logic fits;
    logic range_bad;
    logic [W-1:0] composed;
    assign kept_score = active_op ? best_s[LV][0] : first_s[LV];
    assign value = active_op ? 32'(best_i[LV][0]) : first_s[LV][31:0];
    assign keep = kept_score >= threshold;
    assign fits = active_op || (first_s[LV][AB-1:31] == {(AB-31){first_s[LV][31]}});
    assign range_bad = valid_p[M] && !failed && !pad_p[M] && keep && !fits;
    always_comb begin
        composed = PAD;
        if (!pad_p[M] && keep) begin
            composed[127:0] = rec_p[M][127:0];
            composed[32*active_dst +: 32] = value;
        end
    end
    wire write = valid_p[M] && !failed && !range_bad;
    wire drop = valid_p[M] && (failed || range_bad);

    // the output FIFO and its registered head
    logic [W:0]  fifo [0:FIFO_DEPTH-1];
    assign fifo_empty = (wr_ptr == rd_ptr);

    always_ff @(posedge clk) begin
        if (write) fifo[wr_ptr[FA-1:0]] <= {last_p[M], composed};
        if ((!output_valid || output_ready) && !fifo_empty) {output_last, output_data} <= fifo[rd_ptr[FA-1:0]];
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            wr_ptr <= '0;
            rd_ptr <= '0;
            output_valid <= 1'b0;
            in_flight <= '0;
            batch_open <= 1'b0;
            batch_input_closed <= 1'b0;
            failed <= 1'b0;
            fail_closing <= 1'b0;
            for (int k = 0; k <= M; k++) valid_p[k] <= 1'b0;
        end else begin
            valid_p[0] <= accepted_beat;
            for (int k = 1; k <= M; k++) valid_p[k] <= valid_p[k-1];
            if (write) wr_ptr <= wr_ptr + 1'b1;
            if ((!output_valid || output_ready) && !fifo_empty) begin
                rd_ptr <= rd_ptr + 1'b1;
                output_valid <= 1'b1;
            end else if (output_ready) begin
                output_valid <= 1'b0;
            end
            in_flight <= in_flight + (FA+1)'(accepted_beat) - (FA+1)'(output_fire) - (FA+1)'(drop);
            if (output_fire && output_last) begin
                batch_open <= 1'b0;
                batch_input_closed <= 1'b0;
            end
            if (range_bad) failed <= 1'b1;
            if (drop && last_p[M]) fail_closing <= 1'b1;
            if (state == S_PROBE && fail_closing && fifo_empty && !output_valid) begin
                // the close-out is raised: the next batch may start
                failed <= 1'b0;
                fail_closing <= 1'b0;
                batch_open <= 1'b0;
                batch_input_closed <= 1'b0;
            end
            if (accepted_beat) begin
                if (first_beat) begin
                    batch_open <= 1'b1;
                    active_op <= cfg_op;
                    active_dst <= cfg_dst_field;
                end
                if (input_last) batch_input_closed <= 1'b1;
            end
        end
    end
endmodule

`default_nettype wire
