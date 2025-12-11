#define grid_dim 8
#define EPSILON 1e-4

std::tuple<std::vector<float>, std::vector<float>, int, std::vector<float>, int, int, int> readIOFiles(bool read_inputs)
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

    fileName = folder + "X.data";
    std::vector<float> X = readFile<std::vector<float>>(fileName);
    fileName = folder + "X_int8.data";
    std::vector<float> X_int8 = readFile<std::vector<float>>(fileName);
    fileName = folder + "BLK.data";
    int BLK = readFile<int>(fileName);
    fileName = folder + "Scale.data";
    std::vector<float> Scale = readFile<std::vector<float>>(fileName);
    fileName = folder + "L.data";
    int L = readFile<int>(fileName);
    fileName = folder + "C.data";
    int C = readFile<int>(fileName);
    fileName = folder + "scale_stride.data";
    int scale_stride = readFile<int>(fileName);

    return std::make_tuple(X, X_int8, BLK, Scale, L, C, scale_stride);
}
