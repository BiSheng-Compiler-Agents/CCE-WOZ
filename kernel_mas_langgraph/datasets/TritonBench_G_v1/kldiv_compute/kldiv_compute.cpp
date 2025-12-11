#define grid_dim 1
#define EPSILON 1e-1

std::tuple<std::vector<float>, std::vector<float>, std::vector<float>, int, int> readIOFiles(bool read_inputs)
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

    fileName = folder + "x_ptr.data";
    std::vector<float> x_ptr = readFile<std::vector<float>>(fileName);
    fileName = folder + "y_ptr.data";
    std::vector<float> y_ptr = readFile<std::vector<float>>(fileName);
    fileName = folder + "output_ptr.data";
    std::vector<float> output_ptr = readFile<std::vector<float>>(fileName);
    fileName = folder + "n_elements.data";
    int n_elements = readFile<int>(fileName);
    fileName = folder + "block_size.data";
    int block_size = readFile<int>(fileName);

    return std::make_tuple(x_ptr, y_ptr, output_ptr, n_elements, block_size);
}
