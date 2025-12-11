#define grid_dim 128
#define EPSILON 1e-4

std::tuple<std::vector<float>, std::vector<float>, int, int, int, int> readIOFiles(bool read_inputs)
{
    std::string folder;
    if (read_inputs) {
        folder = "./input_data/";
    } else {
        folder = "./golden_data/";
    }
    std::string fileName;
    std::ifstream ifs;
    std::ifstream::pos_type fileSize;

    fileName = folder + "output_ptr.data";
    std::vector<float> output_ptr = readFile<std::vector<float>>(fileName);
    fileName = folder + "input_ptr.data";
    std::vector<float> input_ptr = readFile<std::vector<float>>(fileName);
    fileName = folder + "input_row_stride.data";
    int input_row_stride = readFile<int>(fileName);
    fileName = folder + "output_row_stride.data";
    int output_row_stride = readFile<int>(fileName);
    fileName = folder + "n_cols.data";
    int n_cols = readFile<int>(fileName);
    fileName = folder + "BLOCK_SIZE.data";
    int BLOCK_SIZE = readFile<int>(fileName);

    return std::make_tuple(output_ptr, input_ptr, input_row_stride, output_row_stride, n_cols, BLOCK_SIZE);
}
