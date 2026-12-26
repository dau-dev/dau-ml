`default_nettype none

// Tree ensemble over one 512-bit row a beat: TREES full trees of depth DEPTH
// over FEATURES unsigned FEATURE_BITS-bit features at bits
// [64 + FEATURE_BITS*f +: FEATURE_BITS] (behind the row's key and value),
// LEAF_BITS-bit signed leaves (dau_ml.tree_ensemble:tree_ensemble_margins is
// the golden).
// MEMORY-BACKED: nodes, leaves and the margin threshold are written by a LOAD
// batch, so a new model of this shape or smaller, or a new threshold, is a
// reload.
//
// A row walks every tree at once: node n goes to 2n+1 when its feature is below
// its threshold, else 2n+2, and the leaves reached sum exactly to the margin
// (dau_ml.tree_ensemble). The core hands on slot 0, the row's quad row, with
// the margin written, sign-extended, into its field cfg_dst_field, and every
// other slot PAD, so a wide core behind it sees one row a beat; a row whose
// margin is below the signed threshold (the LOAD image's first entry) becomes a
// whole PAD beat instead, and the smallest threshold keeps every row. A PAD
// beat passes unscored. Config latches on the first beat of a batch, and a
// batch is accepted only once the one before it has left, so rows never see a
// load or another batch's config. Silent on success.
//
// The pipeline runs free: three stages a level (read the node, select its
// feature, compare), the leaves, then one stage a level of the adder tree, so
// a row's margin is complete at stage M = 3*DEPTH + 1 + $clog2(TREES) and the
// row enters an output FIFO of 2**$clog2(M + 4) entries. input_ready counts the
// rows in flight against the FIFO, so backpressure never stalls the pipeline
// and never drops a row.
module dau_tree_ensemble #(
    parameter int TREES = 100,
    parameter int DEPTH = 6,
    parameter int FEATURES = 28,
    parameter int FEATURE_BITS = 16,
    parameter int LEAF_BITS = 18,
    parameter int SLOTS = 4  // one row a beat
) (
    input  wire logic                   clk,
    input  wire logic                   rst,
    input  wire logic                   cfg_load,       // 1 = this batch is a LOAD image, 0 = rows
    input  wire logic [1:0]             cfg_dst_field,  // field of slot 0 the margin is written to
    input  wire logic                   input_valid,
    output logic                        input_ready,
    input  wire logic [128*SLOTS-1:0]   input_data,
    input  wire logic                   input_last,
    output logic                        output_valid,
    input  wire logic                   output_ready,
    output logic [128*SLOTS-1:0]        output_data,
    output logic                        output_last,
    output logic                        status_valid,
    input  wire logic                   status_ready,
    output logic                        status_error,
    output logic [7:0]                  status_error_code
);
    localparam int FB = FEATURE_BITS;                      // feature and threshold bits
    localparam int LB = LEAF_BITS;                         // leaf bits
    localparam int FID = (FEATURES > 1) ? $clog2(FEATURES) : 1;  // feature-select bits
    localparam int W = 128 * SLOTS;
    localparam int FOFF = 64;                              // bit of the first feature: field 2
    localparam int SL = $clog2(TREES);                     // levels of the adder tree
    localparam int M = 3 * DEPTH + 1 + SL;                 // stage at which the margin is complete
    localparam int FIFO_DEPTH = 1 << $clog2(M + 4);
    localparam int FA = $clog2(FIFO_DEPTH);
    localparam logic [W-1:0] PAD = {W{1'b1}};

    if (SLOTS != 4) begin : g_slots
        $error("dau_tree_ensemble takes one row a beat: SLOTS is 4");
    end
    if (TREES < 1 || TREES > 1024) begin : g_trees
        $error("dau_tree_ensemble takes 1 to 1024 trees");
    end
    if (DEPTH < 1 || DEPTH > 8) begin : g_depth
        $error("dau_tree_ensemble walks trees of depth 1 to 8");
    end
    if (FEATURE_BITS < 1 || FEATURE_BITS > 16) begin : g_feature_bits
        $error("dau_tree_ensemble compares features of 1 to 16 bits: a node stores its threshold in 16");
    end
    if (FEATURES < 1 || FOFF + FEATURES * FEATURE_BITS > W) begin : g_features
        $error("dau_tree_ensemble reads 1 or more features, all inside the row after its key and value");
    end
    if (LEAF_BITS < 2 || LEAF_BITS + SL > 32) begin : g_leaf_bits
        $error("dau_tree_ensemble writes its margin, LEAF_BITS + $clog2(TREES) bits, into a 32-bit field");
    end

    logic input_fire;
    logic output_fire;
    logic first_beat;
    logic accepted_beat;
    logic batch_open;
    logic batch_input_closed;
    logic [1:0] active_dst;
    logic [FA:0] in_flight;

    // the row and its flags, one register per stage: the pipeline never stalls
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

    // The LOAD batch: 1 + TREES*(2**DEPTH - 1 + 2**DEPTH) 32-bit entries,
    // 4*SLOTS a beat (entry i of a beat at [32*i +: 32]), written one a cycle.
    // First the signed margin threshold, then per tree its nodes breadth first
    // as feature << 16 | threshold, then its leaves; the last beat is padded
    // with entries that are ignored. Any other number of beats reports
    // ERR_LOAD.
    localparam int BEAT_ENTRIES = 4 * SLOTS;
    localparam int IW = $clog2(BEAT_ENTRIES);
    localparam int TB = (TREES > 1) ? $clog2(TREES) : 1;
    localparam int LVB = $clog2(DEPTH + 1);
    localparam logic [7:0] ERR_LOAD = 8'd3;

    typedef enum logic [2:0] {
        S_PROBE,       // idle, or scoring rows
        S_LOAD_WRITE,  // writing the held image beat, one entry a cycle
        S_LOAD_ACCEPT, // waiting for the next image beat
        S_DRAIN_LOAD,  // over-long image: consume to input_last, then ERR_LOAD
        S_STATUS       // hold a close-out until accepted
    } state_t;

    state_t state;
    /* verilator lint_off UNUSEDSIGNAL */
    logic [W-1:0]      load_beat;
    logic [31:0]       load_entry;
    /* verilator lint_on UNUSEDSIGNAL */
    logic              load_beat_last;
    logic [IW-1:0]     load_index;
    logic [TB-1:0]     ld_tree;
    logic [LVB-1:0]    ld_level;   // DEPTH = the leaves
    logic [DEPTH-1:0]  ld_offset;
    logic              ld_done;
    logic              ld_head;    // the next entry is the margin threshold
    logic signed [31:0] threshold; // rows whose margin is below it become PAD
    logic              load_we;
    logic              ld_level_end;
    logic              ld_final;
    logic [FID+FB-1:0] load_node;
    logic [LB-1:0]     load_leaf;

    always_comb begin
        unique case (state)
            S_PROBE:                     input_ready = !batch_input_closed && (in_flight < (FA+1)'(FIFO_DEPTH));
            S_LOAD_ACCEPT, S_DRAIN_LOAD: input_ready = 1'b1;
            default:                     input_ready = 1'b0;
        endcase
    end

    assign accepted_beat = input_fire && (state == S_PROBE) && !(first_beat && cfg_load);
    assign load_we = (state == S_LOAD_WRITE) && !ld_done && !ld_head;
    assign load_entry = load_beat[32*load_index +: 32];
    assign load_node = {load_entry[16 +: FID], load_entry[FB-1:0]};
    assign load_leaf = load_entry[LB-1:0];
    // level l holds 2**l entries and the leaves 2**DEPTH
    assign ld_level_end = (ld_offset == DEPTH'((1 << ld_level) - 1));
    assign ld_final = ld_level_end && (ld_level == LVB'(DEPTH)) && (ld_tree == TB'(TREES - 1));

    // written by a LOAD only, which starts with no row in flight
    always_ff @(posedge clk) begin
        if (state == S_LOAD_WRITE && ld_head) threshold <= load_entry;
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            state <= S_PROBE;
            load_beat_last <= 1'b0;
            load_index <= '0;
            ld_tree <= '0;
            ld_level <= '0;
            ld_offset <= '0;
            ld_done <= 1'b0;
            ld_head <= 1'b0;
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
                        ld_tree <= '0;
                        ld_level <= '0;
                        ld_offset <= '0;
                        ld_done <= 1'b0;
                        ld_head <= 1'b1;
                        state <= S_LOAD_WRITE;
                    end
                end
                S_LOAD_WRITE: begin
                    load_index <= load_index + 1'b1;
                    ld_head <= 1'b0;
                    if (load_we) begin
                        if (ld_final) begin
                            ld_done <= 1'b1;
                        end else if (ld_level_end) begin
                            ld_offset <= '0;
                            if (ld_level == LVB'(DEPTH)) begin
                                ld_level <= '0;
                                ld_tree <= ld_tree + 1'b1;
                            end else begin
                                ld_level <= ld_level + 1'b1;
                            end
                        end else begin
                            ld_offset <= ld_offset + 1'b1;
                        end
                    end
                    if (load_index == IW'(BEAT_ENTRIES - 1)) begin
                        // exact when the image ends in this beat and this beat is the last
                        if (load_beat_last) raise(!(ld_done || (load_we && ld_final)));
                        else if (ld_done || (load_we && ld_final)) state <= S_DRAIN_LOAD;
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
                    if (input_fire && input_last) raise(1'b1);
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

    task automatic raise(input logic error);
        begin
            status_valid <= 1'b1;
            status_error <= error;
            status_error_code <= error ? ERR_LOAD : 8'd0;
            state <= S_STATUS;
        end
    endtask

    // level l: read the node (stage 3l+1), select its feature (stage 3l+2),
    // compare (stage 3l+3); path is the l+1 comparisons made so far
    for (genvar l = 0; l < DEPTH; l++) begin : g_level
        logic [FID+FB-1:0] node [TREES];
        logic [FID-1:0] fid [TREES];
        logic [FB-1:0] thr_a [TREES];
        logic [FB-1:0] thr_b [TREES];
        logic [FB-1:0] sel [TREES];
        logic [l:0] path [TREES];
        logic [FB-1:0] feat [0:(1<<FID)-1];
        always_comb begin
            for (int f = 0; f < (1 << FID); f++) feat[f] = '0;
            for (int f = 0; f < FEATURES; f++) feat[f] = rec_p[1 + 3*l][FOFF + FB*f +: FB];
        end
        // each memory is declared in the block that writes and reads it: synthesis
        // maps one written from a nested block to registers, not distributed RAM
        for (genvar t = 0; t < TREES; t++) begin : g_node
            if (l == 0) begin : g_root
                logic [FID+FB-1:0] mem [0:0];
                initial mem[0] = '0;
                always_ff @(posedge clk) begin
                    if (load_we && ld_tree == TB'(t) && ld_level == LVB'(l)) mem[0] <= load_node;
                end
                assign node[t] = mem[0];
            end else begin : g_inner
                logic [FID+FB-1:0] mem [0:(1<<l)-1];
                initial for (int i = 0; i < (1 << l); i++) mem[i] = '0;
                always_ff @(posedge clk) begin
                    if (load_we && ld_tree == TB'(t) && ld_level == LVB'(l)) mem[ld_offset[l-1:0]] <= load_node;
                end
                assign node[t] = mem[g_level[l-1].path[t]];
            end
        end
        always_ff @(posedge clk) begin
            for (int t = 0; t < TREES; t++) begin
                fid[t] <= node[t][FB +: FID];
                thr_a[t] <= node[t][FB-1:0];
                sel[t] <= feat[fid[t]];
                thr_b[t] <= thr_a[t];
            end
        end
        if (l == 0) begin : g_first
            always_ff @(posedge clk) begin
                for (int t = 0; t < TREES; t++) path[t] <= !(sel[t] < thr_b[t]);
            end
        end else begin : g_next
            logic [l-1:0] idx_a [TREES];
            logic [l-1:0] idx_b [TREES];
            always_ff @(posedge clk) begin
                for (int t = 0; t < TREES; t++) begin
                    idx_a[t] <= g_level[l-1].path[t];
                    idx_b[t] <= idx_a[t];
                    path[t] <= {idx_b[t], !(sel[t] < thr_b[t])};
                end
            end
        end
    end

    // the leaves (stage 3*DEPTH + 1)
    logic signed [LB-1:0] leaf_value [TREES];
    logic signed [LB-1:0] sum_0 [TREES];
    for (genvar t = 0; t < TREES; t++) begin : g_leaf
        logic [LB-1:0] mem [0:(1<<DEPTH)-1];
        initial for (int i = 0; i < (1 << DEPTH); i++) mem[i] = '0;
        always_ff @(posedge clk) begin
            if (load_we && ld_tree == TB'(t) && ld_level == LVB'(DEPTH)) mem[ld_offset] <= load_leaf;
        end
        assign leaf_value[t] = mem[g_level[DEPTH-1].path[t]];
    end
    always_ff @(posedge clk) begin
        for (int t = 0; t < TREES; t++) sum_0[t] <= leaf_value[t];
    end

    // the adder tree, one level a stage, each level a bit wider: level k sums
    // pairs of level k-1 and passes an odd one through
    for (genvar k = 1; k <= SL; k++) begin : g_sum
        localparam int N = (TREES + (1 << k) - 1) >> k;
        localparam int P = (TREES + (1 << (k-1)) - 1) >> (k-1);
        logic signed [LB+k-2:0] operand [P];
        logic signed [LB+k-1:0] sum [N];
        if (k == 1) begin : g_leaves
            assign operand = sum_0;
        end else begin : g_sums
            assign operand = g_sum[k-1].sum;
        end
        always_ff @(posedge clk) begin
            for (int i = 0; i < N; i++) begin
                if (2*i + 1 < P) sum[i] <= operand[2*i] + operand[2*i+1];
                else sum[i] <= (LB+k)'(operand[2*i]);
            end
        end
    end
    logic signed [31:0] margin;
    if (SL == 0) begin : g_one_tree
        assign margin = 32'(sum_0[0]);
    end else begin : g_margin
        assign margin = 32'(g_sum[SL].sum[0]);
    end

    // stage M: slot 0 with the margin in its field, the other slots PAD; or
    // the whole beat PAD for a dropped row
    logic [W-1:0] composed;
    logic keep;
    assign keep = margin >= threshold;
    always_comb begin
        composed = PAD;
        if (!pad_p[M] && keep) begin
            composed[127:0] = rec_p[M][127:0];
            composed[32*active_dst +: 32] = margin;
        end
    end

    // the output FIFO and its registered head
    logic [W:0]  fifo [0:FIFO_DEPTH-1];
    logic [FA:0] wr_ptr;
    logic [FA:0] rd_ptr;
    logic        fifo_empty;
    assign fifo_empty = (wr_ptr == rd_ptr);

    always_ff @(posedge clk) begin
        if (valid_p[M]) fifo[wr_ptr[FA-1:0]] <= {last_p[M], composed};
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
            for (int k = 0; k <= M; k++) valid_p[k] <= 1'b0;
        end else begin
            valid_p[0] <= accepted_beat;
            for (int k = 1; k <= M; k++) valid_p[k] <= valid_p[k-1];
            if (valid_p[M]) wr_ptr <= wr_ptr + 1'b1;
            if ((!output_valid || output_ready) && !fifo_empty) begin
                rd_ptr <= rd_ptr + 1'b1;
                output_valid <= 1'b1;
            end else if (output_ready) begin
                output_valid <= 1'b0;
            end
            case ({accepted_beat, output_fire})
                2'b10: in_flight <= in_flight + 1'b1;
                2'b01: in_flight <= in_flight - 1'b1;
                default: ;
            endcase
            if (output_fire && output_last) begin
                batch_open <= 1'b0;
                batch_input_closed <= 1'b0;
            end
            if (accepted_beat) begin
                if (first_beat) begin
                    batch_open <= 1'b1;
                    active_dst <= cfg_dst_field;
                end
                if (input_last) batch_input_closed <= 1'b1;
            end
        end
    end
endmodule

`default_nettype wire
