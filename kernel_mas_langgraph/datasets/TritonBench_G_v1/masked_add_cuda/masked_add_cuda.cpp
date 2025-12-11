#define grid_dim 10
#define EPSILON 1e-4

std::tuple<std::vector<float>, std::vector<float>, std::vector<float>, int, float, int> readIOFiles(bool read_inputs)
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

    fileName = folder + "grad_ptr.data";
    std::vector<float> grad_ptr = readFile<std::vector<float>>(fileName);
    fileName = folder + "p_ptr.data";
    std::vector<float> p_ptr = readFile<std::vector<float>>(fileName);
    fileName = folder + "p_mask_ptr.data";
    std::vector<float> p_mask_ptr = readFile<std::vector<float>>(fileName);
    fileName = folder + "n_elements.data";
    int n_elements = readFile<int>(fileName);
    fileName = folder + "alpha.data";
    float alpha = readFile<float>(fileName);
    fileName = folder + "BLOCK_SIZE.data";
    int BLOCK_SIZE = readFile<int>(fileName);

    return std::make_tuple(grad_ptr, p_ptr, p_mask_ptr, n_elements, alpha, BLOCK_SIZE);
}
