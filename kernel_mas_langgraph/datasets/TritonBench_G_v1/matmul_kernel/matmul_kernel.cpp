#define grid_dim 8
#define EPSILON 1e-4

std::tuple<std::vector<float>, std::vector<float>, std::vector<float>, int, int, int> readIOFiles(bool read_inputs)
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

    fileName = folder + "c_ptr.data";
    std::vector<float> c_ptr = readFile<std::vector<float>>(fileName);
    fileName = folder + "a_ptr.data";
    std::vector<float> a_ptr = readFile<std::vector<float>>(fileName);
    fileName = folder + "b_ptr.data";
    std::vector<float> b_ptr = readFile<std::vector<float>>(fileName);
    fileName = folder + "BLOCK_SIZE_M.data";
    int BLOCK_SIZE_M = readFile<int>(fileName);
    fileName = folder + "BLOCK_SIZE_N.data";
    int BLOCK_SIZE_N = readFile<int>(fileName);
    fileName = folder + "BLOCK_SIZE_K.data";
    int BLOCK_SIZE_K = readFile<int>(fileName);

    return std::make_tuple(c_ptr, a_ptr, b_ptr, BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K);
}
