#define grid_dim 32
#define EPSILON 1e-4

std::tuple<std::vector<float>, std::vector<float>, int> readIOFiles(bool read_inputs)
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

    fileName = folder + "src.data";
    std::vector<float> src = readFile<std::vector<float>>(fileName);
    fileName = folder + "dst.data";
    std::vector<float> dst = readFile<std::vector<float>>(fileName);
    fileName = folder + "block_size.data";
    int block_size = readFile<int>(fileName);

    return std::make_tuple(src, dst, block_size);
}