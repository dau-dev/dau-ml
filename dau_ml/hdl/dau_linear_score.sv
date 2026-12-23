`default_nettype none

// Writes bias + w0*x0 + w1*x1 + w2*x2 + w3*x3 into one field of each quad row,
// where x_i is the int32 field cfg_field_i selects and w_i (cfg_weight_i) and
// bias (cfg_bias) are int32 config values; the other fields pass through, one
// row out per row in (dau_ml.linear:linear_score is the golden). A ROW STAGE:
// it keeps no state across rows, so it sits anywhere in a lane's chain, behind
// stages that derive its inputs (a rolling sum, a difference) and ahead of a
// filter, a top-k or a grouped aggregation that reads the score.
//
// The products are the full 64-bit ones and the sum is 66 bits wide, so the
// score is exact for every int32 input. A term a query does not use has
// weight 0 and adds nothing, whatever field it selects.
//
// The quad row is two 64-bit words, w0 = {field1, field0} and
// w1 = {field3, field2}, so field i is the i-th 32-bit lane of {w1, w0}.
//
// One row per two cycles: a row enters a free-running pipeline as its second
// word is accepted (select, multiply, two adds) and its result leaves through
// a row queue; input_ready counts the rows in flight against the queue, so
// backpressure never stalls the pipeline and never drops a row. Config
// latches on a batch's first row, and a batch is accepted only once the one
// before it has left, so no row is scored with another batch's config.
// Silent on success. Errors, each closing the batch out once the rows already
// forwarded have left: a row torn by input_last on its first word is
// ERR_STREAM; a score outside int32 is ERR_RANGE (that row and those after it
// are not forwarded, and the rest of the batch is consumed), because the
// fields encode the user's columns and a wrapped value would be a wrong answer.
module dau_linear_score (
    input  wire logic        clk,
    input  wire logic        rst,
    input  wire logic [1:0]  cfg_dst_field,
    input  wire logic [1:0]  cfg_field_0,
    input  wire logic [1:0]  cfg_field_1,
    input  wire logic [1:0]  cfg_field_2,
    input  wire logic [1:0]  cfg_field_3,
    input  wire logic [31:0] cfg_weight_0,
    input  wire logic [31:0] cfg_weight_1,
    input  wire logic [31:0] cfg_weight_2,
    input  wire logic [31:0] cfg_weight_3,
    input  wire logic [31:0] cfg_bias,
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
    localparam logic [7:0] ERR_RANGE  = 8'd4;
    localparam int TERMS = 4;
    localparam int QUEUE = 8;  // rows in flight: the pipeline's four and the queue's
    localparam int QA = $clog2(QUEUE);

    function automatic logic [127:0] place_field(input logic [127:0] row, input logic [1:0] dst, input logic [31:0] value);
        place_field = row;
        place_field[dst*32 +: 32] = value;
    endfunction

    typedef enum logic [1:0] {
        MODE_RUN,      // rows flow
        MODE_DISCARD,  // a range error: consume the batch to input_last
        MODE_DRAIN,    // an error: let the rows in flight leave or drop
        MODE_STATUS    // an error is offered until accepted
    } mode_t;

    mode_t mode;
    logic [7:0] pending_code;

    logic        batch_open;
    logic        batch_input_closed;  // the batch's last row is in; no next batch until it leaves
    logic        failed;              // a range error: rows still in the pipeline are dropped
    logic [1:0]  active_dst;
    logic [1:0]  active_field [TERMS];
    logic signed [31:0] active_weight [TERMS];
    logic signed [31:0] active_bias;
    logic        word_idx;
    logic [63:0] w0_q;
    logic [QA:0] in_flight;

    wire [1:0] cfg_field [TERMS] = '{cfg_field_0, cfg_field_1, cfg_field_2, cfg_field_3};
    wire [31:0] cfg_weight [TERMS] = '{cfg_weight_0, cfg_weight_1, cfg_weight_2, cfg_weight_3};

    always_comb begin
        unique case (mode)
            MODE_RUN:     input_ready = !batch_input_closed && (in_flight < (QA+1)'(QUEUE));
            MODE_DISCARD: input_ready = 1'b1;
            default:      input_ready = 1'b0;
        endcase
    end

    wire input_fire = input_valid && input_ready;
    wire first_word = input_fire && !word_idx && (mode == MODE_RUN);
    wire torn = first_word && input_last;
    wire row_fire = input_fire && word_idx && (mode == MODE_RUN);
    wire [127:0] row_in = {input_data, w0_q};

    // stage 1: the operands; stage 2: the products; stage 3: two pair sums;
    // stage 4: the score
    logic         valid_p [1:4];
    logic         last_p  [1:4];
    logic [127:0] row_p   [1:4];
    logic signed [31:0] operand [TERMS];
    logic signed [63:0] product [TERMS];
    logic signed [65:0] pair [2];
    logic signed [65:0] score;

    always_ff @(posedge clk) begin
        for (int i = 0; i < TERMS; i++) begin
            operand[i] <= signed'(row_in[active_field[i]*32 +: 32]);
            product[i] <= 64'(operand[i]) * 64'(active_weight[i]);
        end
        pair[0] <= 66'(product[0]) + 66'(product[1]);
        pair[1] <= 66'(product[2]) + 66'(product[3]);
        score <= pair[0] + pair[1] + 66'(active_bias);
        row_p[1] <= row_in;
        last_p[1] <= input_last;
        for (int k = 2; k <= 4; k++) begin
            row_p[k] <= row_p[k-1];
            last_p[k] <= last_p[k-1];
        end
    end

    // int32 holds the score when bits 65 to 31 are all its sign
    wire fits = score[65:31] == {35{score[31]}};
    wire push = valid_p[4] && !failed && fits;
    wire range_bad = valid_p[4] && !failed && !fits;
    wire drop = valid_p[4] && (failed || !fits);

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
            queue_row[wr_ptr]  <= place_field(row_p[4], active_dst, score[31:0]);
            queue_last[wr_ptr] <= last_p[4];
        end
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            mode               <= MODE_RUN;
            pending_code       <= 8'd0;
            batch_open         <= 1'b0;
            batch_input_closed <= 1'b0;
            failed             <= 1'b0;
            active_dst         <= 2'd0;
            for (int i = 0; i < TERMS; i++) begin
                active_field[i]  <= 2'd0;
                active_weight[i] <= '0;
            end
            active_bias        <= '0;
            word_idx           <= 1'b0;
            w0_q               <= 64'd0;
            in_flight          <= '0;
            for (int k = 1; k <= 4; k++) valid_p[k] <= 1'b0;
            rd_ptr             <= '0;
            wr_ptr             <= '0;
            queue_count        <= '0;
            out_word           <= 1'b0;
            status_valid       <= 1'b0;
            status_error       <= 1'b0;
            status_error_code  <= 8'd0;
        end else begin
            valid_p[1] <= row_fire;
            for (int k = 2; k <= 4; k++) valid_p[k] <= valid_p[k-1];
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
                    for (int i = 0; i < TERMS; i++) begin
                        active_field[i]  <= cfg_field[i];
                        active_weight[i] <= signed'(cfg_weight[i]);
                    end
                    active_bias <= signed'(cfg_bias);
                end
            end
            if (row_fire) begin
                word_idx <= 1'b0;
                if (input_last) begin
                    batch_open <= 1'b0;
                    batch_input_closed <= 1'b1;
                end
            end

            case (mode)
                MODE_RUN: begin
                    if (torn) begin
                        word_idx     <= 1'b0;
                        batch_open   <= 1'b0;
                        pending_code <= ERR_STREAM;
                        mode         <= MODE_DRAIN;
                    end else if (range_bad) begin
                        batch_open   <= 1'b0;
                        pending_code <= ERR_RANGE;
                        // the batch's last row may already be in flight
                        mode         <= (batch_input_closed || (row_fire && input_last)) ? MODE_DRAIN : MODE_DISCARD;
                    end
                end
                MODE_DISCARD: begin
                    if (input_fire && input_last) begin
                        mode <= MODE_DRAIN;
                    end
                end
                MODE_DRAIN: begin
                    if (in_flight == '0) begin
                        word_idx           <= 1'b0;
                        batch_input_closed <= 1'b0;
                        failed             <= 1'b0;
                        status_valid       <= 1'b1;
                        status_error       <= 1'b1;
                        status_error_code  <= pending_code;
                        mode               <= MODE_STATUS;
                    end
                end
                MODE_STATUS: begin
                    if (status_ready) begin
                        status_valid      <= 1'b0;
                        status_error      <= 1'b0;
                        status_error_code <= 8'd0;
                        pending_code      <= 8'd0;
                        mode              <= MODE_RUN;
                    end
                end
                default: mode <= MODE_RUN;
            endcase
        end
    end
endmodule

`default_nettype wire
