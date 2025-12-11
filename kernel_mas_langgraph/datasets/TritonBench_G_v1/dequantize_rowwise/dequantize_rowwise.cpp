#define grid_dim 10
#define EPSILON 1e-4

std::tuple<std::vector<float>, std::vector<float>, std::vector<float>, float, int, int, int> readIOFiles(bool read_inputs)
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
    fileName = folder + "state_x.data";
    std::vector<float> state_x = readFile<std::vector<float>>(fileName);
    fileName = folder + "output_ptr.data";
    std::vector<float> output_ptr = readFile<std::vector<float>>(fileName);
    fileName = folder + "inv_127.data";
    float inv_127 = readFile<float>(fileName);
    fileName = folder + "n_elements.data";
    int n_elements = readFile<int>(fileName);
    fileName = folder + "block_size.data";
    int block_size = readFile<int>(fileName);
    fileName = folder + "p2.data";
    int p2 = readFile<int>(fileName);

    return std::make_tuple(x_ptr, state_x, output_ptr, inv_127, n_elements, block_size, p2);
}
