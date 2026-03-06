#define grid_dim 1
#define EPSILON 1e-4

std::tuple<std::vector<float>, std::vector<float>, std::vector<float>, std::vector<float>, int, int, int, int, int, int, int, int, int, int, int, int, int, int, float, int, int, int> readIOFiles(bool read_inputs)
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

    fileName = folder + "Q.data";
    std::vector<float> Q = readFile<std::vector<float>>(fileName);
    fileName = folder + "K.data";
    std::vector<float> K = readFile<std::vector<float>>(fileName);
    fileName = folder + "V.data";
    std::vector<float> V = readFile<std::vector<float>>(fileName);
    fileName = folder + "Out.data";
    std::vector<float> Out = readFile<std::vector<float>>(fileName);

    fileName = folder + "stride_qb.data";
    int stride_qb = readFile<int>(fileName);
    fileName = folder + "stride_qh.data";
    int stride_qh = readFile<int>(fileName);
    fileName = folder + "stride_qm.data";
    int stride_qm = readFile<int>(fileName);

    fileName = folder + "stride_kb.data";
    int stride_kb = readFile<int>(fileName);
    fileName = folder + "stride_kh.data";
    int stride_kh = readFile<int>(fileName);
    fileName = folder + "stride_kn.data";
    int stride_kn = readFile<int>(fileName);

    fileName = folder + "stride_vb.data";
    int stride_vb = readFile<int>(fileName);
    fileName = folder + "stride_vh.data";
    int stride_vh = readFile<int>(fileName);
    fileName = folder + "stride_vn.data";
    int stride_vn = readFile<int>(fileName);

    fileName = folder + "stride_ob.data";
    int stride_ob = readFile<int>(fileName);
    fileName = folder + "stride_oh.data";
    int stride_oh = readFile<int>(fileName);
    fileName = folder + "stride_om.data";
    int stride_om = readFile<int>(fileName);

    fileName = folder + "nheads.data";
    int nheads = readFile<int>(fileName);
    fileName = folder + "seqlen_k.data";
    int seqlen_k = readFile<int>(fileName);
    fileName = folder + "softmax_scale.data";
    float softmax_scale = readFile<float>(fileName);

    fileName = folder + "BLOCK_HEADDIM.data";
    int BLOCK_HEADDIM = readFile<int>(fileName);
    fileName = folder + "BLOCK_M.data";
    int BLOCK_M = readFile<int>(fileName);
    fileName = folder + "BLOCK_N.data";
    int BLOCK_N = readFile<int>(fileName);

    return std::make_tuple(Q, K, V, Out, stride_qb, stride_qh, stride_qm, stride_kb, stride_kh, stride_kn, stride_vb, stride_vh, stride_vn, stride_ob, stride_oh, stride_om, nheads, seqlen_k, softmax_scale, BLOCK_HEADDIM, BLOCK_M, BLOCK_N);
}