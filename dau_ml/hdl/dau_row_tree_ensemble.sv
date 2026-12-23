`default_nettype none

// A tree ensemble over the four int32 fields of each quad row, its margin
// written into one field (cfg_dst_field) and the other fields passed through,
// one row out per row in (dau_ml.row_tree_ensemble:row_tree_ensemble_rows is
// the golden). A ROW STAGE: it keeps no state across rows, so a tree score can
// follow row stages that derive its features (a rolling sum, a difference) and
// feed a filter, a top-k or a grouped aggregation in the same lane.
//
// TREES full trees of depth DEPTH. Node n of a tree goes to 2n+1 when the
// signed field it names is below its signed 32-bit threshold, else to 2n+2;
// the walk ends on a leaf, a signed 32-bit value, and the margin is the exact
// sum of the leaves reached, 32 + log2(TREES) bits wide. A margin outside
// int32 is ERR_RANGE: that row and the rest of the batch are not forwarded,
// because a wrapped value would be a wrong answer.
//
// The quad row is two 64-bit words, w0 = {field1, field0} and
// w1 = {field3, field2}, so field i is the i-th 32-bit lane of {w1, w0}.
//
// MEMORY-BACKED: a LOAD batch (cfg_load = 1) writes the model, so a retrained
// model of this shape, or a smaller one padded to it, is a reload, not a
// rebuild. The image is 32-bit entries, two a word (the low one first): per
// tree, its nodes breadth first as a field index then a threshold, then its
// leaves; it is padded to whole quad rows (four entries), and any other
// number of words is ERR_LOAD. A load closes out clean.
//
// One row per two cycles: a row enters a free-running pipeline as its second
// word is accepted (two stages a level: read the node, compare; then the
// leaves and one stage a level of the adder tree), and leaves through a row
// queue; input_ready counts the rows in flight against the queue, so
// backpressure never stalls the pipeline and never drops a row. Config
// latches on a batch's first row, and a batch is accepted only once the one
// before it has left. Silent on success. A row torn by input_last on its
// first word is ERR_STREAM. Every error closes the batch out once the rows
// already forwarded have left.
module dau_row_tree_ensemble #(
    parameter int TREES = 32,
    parameter int DEPTH = 4
) (
    input  wire logic        clk,
    input  wire logic        rst,
    input  wire logic        cfg_load,       // 1 = this batch is a LOAD image, 0 = rows
    input  wire logic [1:0]  cfg_dst_field,
    input  wire logic        input_valid,
    output logic             input_ready,
    input  wire logic [63:0] input_data,
    input  wire logic        input_last,
    output logic             output_valid,
    input  wire logic        output_ready,
    output logic [63:0]      output_data,
    output logic             output_last,
    output logic             status_valid,
    input  wire logic        status_ready,
    output logic             status_error,
    output logic [7:0]       status_error_code
);
    localparam logic [7:0] ERR_STREAM = 8'd2;
    localparam logic [7:0] ERR_LOAD   = 8'd3;
    localparam logic [7:0] ERR_RANGE  = 8'd4;
    localparam int LV = (TREES > 1) ? $clog2(TREES) : 0;  // levels of the adder tree
    localparam int P = 1 << LV;
    localparam int SW = 33 + LV;                          // sum bits
    localparam int M = 2 * DEPTH + 2 + LV;                // stage at which the margin is ready
    localparam int QUEUE = 1 << $clog2(M / 2 + 4);        // rows in flight
    localparam int QA = $clog2(QUEUE);
    localparam int NODES = (1 << DEPTH) - 1;
    localparam int LEAVES = 1 << DEPTH;
    localparam int ENTRIES = TREES * (2 * NODES + LEAVES);
    localparam int WORDS = 2 * ((ENTRIES + 3) / 4);
    localparam int WB = $clog2(WORDS + 1);
    localparam int TB = (TREES > 1) ? $clog2(TREES) : 1;
    localparam int LVB = $clog2(DEPTH + 1);

    if (TREES < 1 || TREES > 256) begin : g_trees
        $error("dau_row_tree_ensemble holds 1 to 256 trees");
    end
    if (DEPTH < 1 || DEPTH > 8) begin : g_depth
        $error("dau_row_tree_ensemble walks trees of depth 1 to 8");
    end

    function automatic logic [127:0] place_field(input logic [127:0] row, input logic [1:0] dst, input logic [31:0] value);
        place_field = row;
        place_field[dst*32 +: 32] = value;
    endfunction

    typedef enum logic [2:0] {
        S_RUN,         // rows flow
        S_DISCARD,     // a range error: consume the batch to input_last
        S_DRAIN,       // an error: let the rows in flight leave or drop
        S_STATUS,      // a close-out is offered until accepted
        S_LOAD_WRITE,  // writing the held image word, one entry a cycle
        S_LOAD_ACCEPT, // waiting for the next image word
        S_DRAIN_LOAD   // an over-long image: consume to input_last, then ERR_LOAD
    } state_t;

    state_t state;
    logic [7:0] pending_code;

    logic        batch_open;
    logic        batch_input_closed;
    logic        failed;
    logic [1:0]  active_dst;
    logic        word_idx;
    logic [63:0] w0_q;
    logic [QA:0] in_flight;

    // the LOAD path
    logic [63:0]    load_word;
    logic           load_word_last;
    logic           load_index;  // the entry of the held word being written
    logic [WB-1:0]  ld_words;    // image words accepted so far
    logic [TB:0]    ld_tree;
    logic [LVB-1:0] ld_level;    // DEPTH = the leaves
    logic [7:0]     ld_offset;
    logic           ld_half;     // a node's second entry, its threshold
    logic [1:0]     ld_field;    // a node's first entry, until its threshold
    logic           ld_done;
    wire [31:0] load_entry = load_index ? load_word[63:32] : load_word[31:0];
    wire load_we = (state == S_LOAD_WRITE) && !ld_done;
    wire ld_level_end = ld_offset == 8'((1 << ld_level) - 1) && (ld_level == LVB'(DEPTH) || ld_half);

    always_comb begin
        unique case (state)
            S_RUN:                       input_ready = !batch_input_closed && (in_flight < (QA+1)'(QUEUE));
            S_DISCARD, S_LOAD_ACCEPT,
            S_DRAIN_LOAD:                input_ready = 1'b1;
            default:                     input_ready = 1'b0;
        endcase
    end

    wire input_fire = input_valid && input_ready;
    wire load_start = input_fire && (state == S_RUN) && !batch_open && !word_idx && cfg_load;
    wire first_word = input_fire && (state == S_RUN) && !word_idx && !load_start;
    wire torn = first_word && input_last;
    wire row_fire = input_fire && (state == S_RUN) && word_idx;
    wire [127:0] row_in = {input_data, w0_q};

    // the model: written by a LOAD only, which starts with no row in flight.
    // Level l of a tree holds its 2**l nodes as {field, threshold}.
    logic [DEPTH:0] path [0:DEPTH][TREES];  // path[l] holds l bits
    logic [33:0]    node_rd [DEPTH][TREES];
    for (genvar l = 0; l < DEPTH; l++) begin : g_level
        for (genvar t = 0; t < TREES; t++) begin : g_tree
            wire write = load_we && ld_half && ld_level == LVB'(l) && ld_tree == (TB+1)'(t);
            if (l == 0) begin : g_root
                logic [33:0] root;
                always_ff @(posedge clk) if (write) root <= {ld_field, load_entry};
                assign node_rd[l][t] = root;
            end else begin : g_nodes
                logic [33:0] mem [1 << l];
                always_ff @(posedge clk) if (write) mem[ld_offset[l-1:0]] <= {ld_field, load_entry};
                assign node_rd[l][t] = mem[path[l][t][l-1:0]];
            end
        end
    end
    logic [31:0] leaf_mem [TREES][LEAVES];
    always_ff @(posedge clk) begin
        if (load_we && ld_level != LVB'(DEPTH) && !ld_half) ld_field <= load_entry[1:0];
        for (int t = 0; t < TREES; t++) begin
            if (load_we && ld_level == LVB'(DEPTH) && ld_tree == (TB+1)'(t)) leaf_mem[t][ld_offset[DEPTH-1:0]] <= load_entry;
        end
    end

    // stage 1: the row; per level l, stage 2l+2 reads each tree's node at its
    // path so far and stage 2l+3 extends the path by the comparison
    logic         valid_p [1:M];
    logic         last_p  [1:M];
    logic [127:0] row_p   [1:M];
    logic [DEPTH:0] hold [DEPTH][TREES];
    logic [33:0]    node [DEPTH][TREES];
    logic signed [SW-1:0] sum [0:LV][P];

    always_ff @(posedge clk) begin
        row_p[1] <= row_in;
        last_p[1] <= input_last;
        for (int k = 2; k <= M; k++) begin
            row_p[k] <= row_p[k-1];
            last_p[k] <= last_p[k-1];
        end
        for (int t = 0; t < TREES; t++) path[0][t] <= '0;
        for (int l = 0; l < DEPTH; l++) begin
            for (int t = 0; t < TREES; t++) begin
                node[l][t] <= node_rd[l][t];
                hold[l][t] <= path[l][t];
                path[l+1][t] <= {hold[l][t][DEPTH-1:0], !(signed'(row_p[2*l+2][node[l][t][33:32]*32 +: 32]) < signed'(node[l][t][31:0]))};
            end
        end
        for (int t = 0; t < TREES; t++) sum[0][t] <= SW'(signed'(leaf_mem[t][path[DEPTH][t][DEPTH-1:0]]));
        for (int t = TREES; t < P; t++) sum[0][t] <= '0;
        for (int v = 1; v <= LV; v++) begin
            for (int i = 0; i < (P >> v); i++) sum[v][i] <= sum[v-1][2*i] + sum[v-1][2*i+1];
        end
    end

    wire signed [SW-1:0] margin = sum[LV][0];
    wire fits = margin[SW-1:31] == {(SW-31){margin[31]}};
    wire push = valid_p[M] && !failed && fits;
    wire range_bad = valid_p[M] && !failed && !fits;
    wire drop = valid_p[M] && (failed || !fits);

    logic [127:0] queue_row  [QUEUE];
    logic         queue_last [QUEUE];
    logic [QA-1:0] rd_ptr;
    logic [QA-1:0] wr_ptr;
    logic [QA:0]   queue_count;
    logic          out_word;

    assign output_valid = queue_count != '0;
    assign output_data  = out_word ? queue_row[rd_ptr][127:64] : queue_row[rd_ptr][63:0];
    assign output_last  = out_word && queue_last[rd_ptr];
    wire output_fire = output_valid && output_ready;
    wire pop = output_fire && out_word;

    always_ff @(posedge clk) begin
        if (push) begin
            queue_row[wr_ptr]  <= place_field(row_p[M], active_dst, margin[31:0]);
            queue_last[wr_ptr] <= last_p[M];
        end
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            state              <= S_RUN;
            pending_code       <= 8'd0;
            batch_open         <= 1'b0;
            batch_input_closed <= 1'b0;
            failed             <= 1'b0;
            active_dst         <= 2'd0;
            word_idx           <= 1'b0;
            w0_q               <= 64'd0;
            in_flight          <= '0;
            for (int k = 1; k <= M; k++) valid_p[k] <= 1'b0;
            rd_ptr             <= '0;
            wr_ptr             <= '0;
            queue_count        <= '0;
            out_word           <= 1'b0;
            load_word_last     <= 1'b0;
            load_index         <= 1'b0;
            ld_words           <= '0;
            ld_tree            <= '0;
            ld_level           <= '0;
            ld_offset          <= '0;
            ld_half            <= 1'b0;
            ld_done            <= 1'b0;
            status_valid       <= 1'b0;
            status_error       <= 1'b0;
            status_error_code  <= 8'd0;
        end else begin
            valid_p[1] <= row_fire;
            for (int k = 2; k <= M; k++) valid_p[k] <= valid_p[k-1];
            if (push) wr_ptr <= wr_ptr + 1'b1;
            if (pop) rd_ptr <= rd_ptr + 1'b1;
            queue_count <= queue_count + (QA+1)'(push) - (QA+1)'(pop);
            in_flight <= in_flight + (QA+1)'(row_fire) - (QA+1)'(pop) - (QA+1)'(drop);
            if (output_fire) out_word <= !out_word;
            if (pop && queue_last[rd_ptr]) batch_input_closed <= 1'b0;
            if (range_bad) failed <= 1'b1;

            if (first_word) begin
                word_idx <= 1'b1;
                w0_q <= input_data;
                if (!batch_open) begin
                    batch_open <= 1'b1;
                    active_dst <= cfg_dst_field;
                end
            end
            if (row_fire) begin
                word_idx <= 1'b0;
                if (input_last) begin
                    batch_open <= 1'b0;
                    batch_input_closed <= 1'b1;
                end
            end
            if (load_we) begin
                // the next entry: a node's threshold after its field, the
                // next node or leaf, the next level, the next tree
                if (ld_level != LVB'(DEPTH) && !ld_half) begin
                    ld_half <= 1'b1;
                end else begin
                    ld_half <= 1'b0;
                    if (!ld_level_end) begin
                        ld_offset <= ld_offset + 1'b1;
                    end else begin
                        ld_offset <= '0;
                        if (ld_level != LVB'(DEPTH)) begin
                            ld_level <= ld_level + 1'b1;
                        end else begin
                            ld_level <= '0;
                            ld_tree <= ld_tree + 1'b1;
                            if (ld_tree == (TB+1)'(TREES - 1)) ld_done <= 1'b1;
                        end
                    end
                end
            end

            case (state)
                S_RUN: begin
                    if (load_start) begin
                        load_word      <= input_data;
                        load_word_last <= input_last;
                        load_index     <= 1'b0;
                        ld_words       <= WB'(1);
                        ld_tree        <= '0;
                        ld_level       <= '0;
                        ld_offset      <= '0;
                        ld_half        <= 1'b0;
                        ld_done        <= 1'b0;
                        state          <= S_LOAD_WRITE;
                    end else if (torn) begin
                        word_idx     <= 1'b0;
                        batch_open   <= 1'b0;
                        pending_code <= ERR_STREAM;
                        state        <= S_DRAIN;
                    end else if (range_bad) begin
                        batch_open   <= 1'b0;
                        pending_code <= ERR_RANGE;
                        // the batch's last row may already be in flight
                        state        <= (batch_input_closed || (row_fire && input_last)) ? S_DRAIN : S_DISCARD;
                    end
                end
                S_DISCARD: begin
                    if (input_fire && input_last) state <= S_DRAIN;
                end
                S_DRAIN: begin
                    if (in_flight == '0) begin
                        word_idx           <= 1'b0;
                        batch_input_closed <= 1'b0;
                        failed             <= 1'b0;
                        raise(pending_code);
                    end
                end
                S_LOAD_WRITE: begin
                    load_index <= !load_index;
                    if (load_index) begin
                        if (load_word_last) raise(ld_words == WB'(WORDS) ? 8'd0 : ERR_LOAD);
                        else if (ld_words == WB'(WORDS)) state <= S_DRAIN_LOAD;
                        else state <= S_LOAD_ACCEPT;
                    end
                end
                S_LOAD_ACCEPT: begin
                    if (input_fire) begin
                        load_word      <= input_data;
                        load_word_last <= input_last;
                        ld_words       <= ld_words + 1'b1;
                        state          <= S_LOAD_WRITE;
                    end
                end
                S_DRAIN_LOAD: begin
                    if (input_fire && input_last) raise(ERR_LOAD);
                end
                S_STATUS: begin
                    if (status_ready) begin
                        status_valid      <= 1'b0;
                        status_error      <= 1'b0;
                        status_error_code <= 8'd0;
                        pending_code      <= 8'd0;
                        state             <= S_RUN;
                    end
                end
                default: state <= S_RUN;
            endcase
        end
    end

    task automatic raise(input logic [7:0] code);
        begin
            status_valid      <= 1'b1;
            status_error      <= code != 8'd0;
            status_error_code <= code;
            state             <= S_STATUS;
        end
    endtask
endmodule

`default_nettype wire
