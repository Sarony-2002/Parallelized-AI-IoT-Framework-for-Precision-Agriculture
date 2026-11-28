#include <opencv2/core.hpp>
#include <opencv2/ml.hpp>
#include <opencv2/core/utils/logger.hpp>
#include <xgboost/c_api.h>

#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <algorithm>
#include <numeric>
#include <random>
#include <cmath>
#include <cctype>
#include <map>
#include <chrono>
#include <cstdlib>

// ------- OpenMP race-condition experiment modes -------
#define METRIC_MODE_RACE       1
#define METRIC_MODE_CRITICAL   2
#define METRIC_MODE_ATOMIC     3
#define METRIC_MODE_REDUCTION  4

#ifndef METRIC_MODE
#define METRIC_MODE METRIC_MODE_CRITICAL
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

using namespace std;
using namespace cv;
using namespace cv::ml;

// --------------------- small timing helpers ---------------------
using clk = std::chrono::steady_clock;

static inline double ms_since(const clk::time_point& a, const clk::time_point& b){
    return std::chrono::duration<double, std::milli>(b - a).count();
}

struct BenchBlock {
    std::string name;
    clk::time_point t0;
    double* out_ms;
    explicit BenchBlock(std::string n, double* out) : name(std::move(n)), t0(clk::now()), out_ms(out) {}
    ~BenchBlock(){
        if (out_ms) *out_ms = ms_since(t0, clk::now());
    }
};

// --------------------- helpers ---------------------
static inline void XGB_CHECK(int code, const char* where){
    if (code != 0){
        const char* msg = XGBGetLastError();
        std::cerr << "[XGBoost] Error at " << where << ": " << (msg? msg : "(unknown)") << "\n";
        std::abort();
    }
}

static inline string trim_ws(string s){
    s.erase(remove_if(s.begin(), s.end(), ::isspace), s.end());
    return s;
}
static inline float parse_or_nan(const string& s){
    if (s.empty()) return numeric_limits<float>::quiet_NaN();
    char* end=nullptr; double v = strtod(s.c_str(), &end);
    if (!end || *end!='\0') return numeric_limits<float>::quiet_NaN();
    return static_cast<float>(v);
}

struct Metrics {
    double acc=0, prec_macro=0, rec_macro=0, f1_macro=0;
    vector<vector<int>> cm; // KxK
};

// NOTE: This function still contains optional OpenMP guards.
// If you compile WITHOUT -fopenmp, it runs sequentially.
static Metrics compute_metrics(const vector<int>& ytrue, const vector<int>& ypred, int K){
    Metrics m;
    m.cm.assign(K, vector<int>(K, 0));

    int correct = 0;
    double prec_sum = 0.0, rec_sum = 0.0, f1_sum = 0.0;

    // ================== FIRST REGION ==================
#if METRIC_MODE == METRIC_MODE_RACE
    #ifdef _OPENMP
    #pragma omp parallel for
    #endif
    for (size_t i=0; i<ytrue.size(); ++i){
        int t = ytrue[i], p = ypred[i];
        if (t>=0 && t<K && p>=0 && p<K){
            m.cm[t][p]++;
            if (t == p) correct++;
        }
    }
#elif METRIC_MODE == METRIC_MODE_CRITICAL
    #ifdef _OPENMP
    #pragma omp parallel for
    #endif
    for (size_t i=0; i<ytrue.size(); ++i){
        int t = ytrue[i], p = ypred[i];
        if (t>=0 && t<K && p>=0 && p<K){
            #ifdef _OPENMP
            #pragma omp critical
            #endif
            {
                m.cm[t][p]++;
                if (t == p) correct++;
            }
        }
    }
#elif METRIC_MODE == METRIC_MODE_ATOMIC
    #ifdef _OPENMP
    #pragma omp parallel for
    #endif
    for (size_t i=0; i<ytrue.size(); ++i){
        int t = ytrue[i], p = ypred[i];
        if (t>=0 && t<K && p>=0 && p<K){
            #ifdef _OPENMP
            #pragma omp atomic
            #endif
            m.cm[t][p]++;
            if (t == p){
                #ifdef _OPENMP
                #pragma omp atomic
                #endif
                correct++;
            }
        }
    }
#elif METRIC_MODE == METRIC_MODE_REDUCTION
    #ifdef _OPENMP
    #pragma omp parallel for reduction(+:correct)
    #endif
    for (size_t i=0; i<ytrue.size(); ++i){
        int t = ytrue[i], p = ypred[i];
        if (t>=0 && t<K && p>=0 && p<K){
            #ifdef _OPENMP
            #pragma omp atomic
            #endif
            m.cm[t][p]++;
            if (t == p) correct++;
        }
    }
#endif

    // ================== SECOND REGION ==================
#if METRIC_MODE == METRIC_MODE_RACE
    #ifdef _OPENMP
    #pragma omp parallel for
    #endif
    for (int c=0; c<K; ++c){
        int TP = m.cm[c][c], FP = 0, FN = 0;
        for (int r=0; r<K; ++r) if (r!=c) FP += m.cm[r][c];
        for (int k=0; k<K; ++k) if (k!=c) FN += m.cm[c][k];

        double prec = (TP+FP)? (double)TP/(TP+FP) : 0.0;
        double rec  = (TP+FN)? (double)TP/(TP+FN) : 0.0;
        double f1   = (prec+rec>0)? 2*prec*rec/(prec+rec) : 0.0;

        prec_sum += prec;
        rec_sum  += rec;
        f1_sum   += f1;
    }
#elif METRIC_MODE == METRIC_MODE_CRITICAL
    #ifdef _OPENMP
    #pragma omp parallel for
    #endif
    for (int c=0; c<K; ++c){
        int TP = m.cm[c][c], FP = 0, FN = 0;
        for (int r=0; r<K; ++r) if (r!=c) FP += m.cm[r][c];
        for (int k=0; k<K; ++k) if (k!=c) FN += m.cm[c][k];

        double prec = (TP+FP)? (double)TP/(TP+FP) : 0.0;
        double rec  = (TP+FN)? (double)TP/(TP+FN) : 0.0;
        double f1   = (prec+rec>0)? 2*prec*rec/(prec+rec) : 0.0;

        #ifdef _OPENMP
        #pragma omp critical
        #endif
        {
            prec_sum += prec;
            rec_sum  += rec;
            f1_sum   += f1;
        }
    }
#elif METRIC_MODE == METRIC_MODE_ATOMIC
    #ifdef _OPENMP
    #pragma omp parallel for
    #endif
    for (int c=0; c<K; ++c){
        int TP = m.cm[c][c], FP = 0, FN = 0;
        for (int r=0; r<K; ++r) if (r!=c) FP += m.cm[r][c];
        for (int k=0; k<K; ++k) if (k!=c) FN += m.cm[c][k];

        double prec = (TP+FP)? (double)TP/(TP+FP) : 0.0;
        double rec  = (TP+FN)? (double)TP/(TP+FN) : 0.0;
        double f1   = (prec+rec>0)? 2*prec*rec/(prec+rec) : 0.0;

        #ifdef _OPENMP
        #pragma omp atomic
        #endif
        prec_sum += prec;
        #ifdef _OPENMP
        #pragma omp atomic
        #endif
        rec_sum += rec;
        #ifdef _OPENMP
        #pragma omp atomic
        #endif
        f1_sum += f1;
    }
#elif METRIC_MODE == METRIC_MODE_REDUCTION
    #ifdef _OPENMP
    #pragma omp parallel for reduction(+:prec_sum,rec_sum,f1_sum)
    #endif
    for (int c=0; c<K; ++c){
        int TP = m.cm[c][c], FP = 0, FN = 0;
        for (int r=0; r<K; ++r) if (r!=c) FP += m.cm[r][c];
        for (int k=0; k<K; ++k) if (k!=c) FN += m.cm[c][k];

        double prec = (TP+FP)? (double)TP/(TP+FP) : 0.0;
        double rec  = (TP+FN)? (double)TP/(TP+FN) : 0.0;
        double f1   = (prec+rec>0)? 2*prec*rec/(prec+rec) : 0.0;

        prec_sum += prec;
        rec_sum  += rec;
        f1_sum   += f1;
    }
#endif

    m.acc        = (ytrue.empty()? 0.0 : (double)correct / (double)ytrue.size());
    m.prec_macro = (K? prec_sum / K : 0.0);
    m.rec_macro  = (K? rec_sum  / K : 0.0);
    m.f1_macro   = (K? f1_sum   / K : 0.0);
    return m;
}

static void print_metrics(const string& name,
                          double train_ms, double infer_ms, double eval_ms,
                          const Metrics& m){
    cout << "\n====== " << name << " ======\n";
    cout << "Training time:  " << train_ms << " ms\n";
    cout << "Inference time: " << infer_ms << " ms\n";
    cout << "Eval time:      " << eval_ms << " ms\n";
    cout << "Accuracy: " << m.acc << "\n";
    cout << "Macro Precision: " << m.prec_macro << "\n";
    cout << "Macro Recall: " << m.rec_macro << "\n";
    cout << "Macro F1: " << m.f1_macro << "\n";
    cout << "Confusion Matrix (rows=true, cols=pred):\n";
    for (auto& row: m.cm){
        for (size_t j=0;j<row.size();++j) cout << row[j] << (j+1==row.size()?'\n':' ');
    }
}

int main(int argc, char** argv){
    // ----------------- end-to-end timer (whole program) -----------------
    const auto program_t0 = clk::now();

    cout << "[INFO] METRIC_MODE = ";
    #if METRIC_MODE == METRIC_MODE_RACE
    cout << "RACE (UNSAFE)\n";
    #elif METRIC_MODE == METRIC_MODE_CRITICAL
    cout << "CRITICAL (SAFE)\n";
    #elif METRIC_MODE == METRIC_MODE_ATOMIC
    cout << "ATOMIC (SAFE)\n";
    #elif METRIC_MODE == METRIC_MODE_REDUCTION
    cout << "REDUCTION (SAFE)\n";
    #else
    cout << "UNKNOWN\n";
    #endif

    if (argc < 3) {
        cout << "Usage: ./rf_train <label_col> <test_ratio> [threads=1] [k=5] [augment=1] [aug_noise=0.05]\n";
        return 1;
    }

    // NOTE: keep your CSV path as-is (same as your original).
    string csv_path = "/Users/ykalsuhaili/Downloads/water_potability 2.csv";

    string label_col = argv[1];
    double test_ratio = stod(argv[2]);
    int threads    = (argc >= 4) ? max(1, atoi(argv[3])) : 1;
    int knn_k      = (argc >= 5) ? max(1, atoi(argv[4])) : 5;
    int augment_on = (argc >= 6) ? atoi(argv[5]) : 1;
    double aug_noise = (argc >= 7) ? atof(argv[6]) : 0.05;

    if (test_ratio <= 0.0 || test_ratio >= 0.9) test_ratio = 0.2;

    // For *sequential baseline*, run with threads=1.
    // We still set env/thread caps so libraries don't secretly parallelize.
    string thr = to_string(max(1, threads));
    setenv("OMP_NUM_THREADS", thr.c_str(), 1);
    setenv("OPENBLAS_NUM_THREADS", thr.c_str(), 1);
    setenv("MKL_NUM_THREADS", thr.c_str(), 1);

    cv::utils::logging::setLogLevel(cv::utils::logging::LOG_LEVEL_SILENT);
    setNumThreads(max(1, threads));

    #ifdef _OPENMP
    omp_set_num_threads(max(1, threads));
    #endif

    // ----------------- timers for sequential benchmarking -----------------
    double io_ms = 0.0;
    double preprocess_ms = 0.0;

    // =============== I/O + CSV parse ===============
    vector<vector<float>> feats_raw;
    vector<int> y;
    int total_rows=0, dropped_label=0;
    vector<string> cols;
    int label_idx = -1;

    {
        BenchBlock bb("io", &io_ms);

        ifstream fin(csv_path);
        if (!fin.is_open()){
            cerr << "Error: cannot open " << csv_path << "\n";
            return 1;
        }

        // header
        string header;
        getline(fin, header);
        string token;
        stringstream hs(header);
        while (getline(hs, token, ',')) cols.push_back(trim_ws(token));

        for (int i=0;i<(int)cols.size();++i){
            if (cols[i] == label_col){ label_idx = i; break; }
        }
        if (label_idx < 0){
            cerr << "Error: label column " << label_col << " not found.\n";
            return 1;
        }

        // load rows
        string line;
        while (getline(fin, line)){
            ++total_rows;
            stringstream ls(line);
            vector<string> toks;
            string t;
            while (getline(ls, t, ',')) toks.push_back(t);
            if ((int)toks.size() < (int)cols.size()) toks.resize(cols.size());

            string lab_s = trim_ws(toks[label_idx]);
            if (lab_s.empty()){ ++dropped_label; continue; }
            int lab = (int)strtol(lab_s.c_str(), nullptr, 10);

            vector<float> row;
            row.reserve(cols.size()-1);
            for (int c=0;c<(int)cols.size();++c){
                if (c==label_idx) continue;
                row.push_back(parse_or_nan(toks[c]));
            }
            feats_raw.push_back(std::move(row));
            y.push_back(lab);
        }
        fin.close();
    }

    // =============== preprocessing (split + stats + feature build + aug) ===============
    Mat Xtr, Xte, Ytr_i, Yte_i, Ytr_f, Yte_f;
    int N=0, D=0, K=0, Ntr=0, Nte=0;

    {
        BenchBlock bb("preprocess", &preprocess_ms);

        N = (int)feats_raw.size();
        D = (int)feats_raw[0].size();

        // class map
        map<int,int> class_count;
        for (int lab: y) class_count[lab]++;
        map<int,int> class_to_idx;
        for (auto& kv: class_count){ class_to_idx[kv.first]=K++; }

        cout << "[INFO] Total rows: " << total_rows
             << " | Kept (label present): " << N
             << " | Dropped (label null): " << dropped_label << "\n";
        cout << "[INFO] Features: " << D << " | Classes: " << K << "\n";

        // stratified split
        vector<vector<int>> by_class(K);
        for (int i=0;i<N;++i) by_class[class_to_idx[y[i]]].push_back(i);

        mt19937 rng(23);
        for (auto& v: by_class) shuffle(v.begin(), v.end(), rng);

        auto split_count = [&](int n){ return (int)floor(test_ratio * n); };
        vector<int> train_idx, test_idx;
        for (int c=0;c<K;++c){
            int ntest = split_count((int)by_class[c].size());
            test_idx.insert(test_idx.end(), by_class[c].begin(), by_class[c].begin()+ntest);
            train_idx.insert(train_idx.end(), by_class[c].begin()+ntest, by_class[c].end());
        }
        shuffle(train_idx.begin(), train_idx.end(), rng);
        shuffle(test_idx.begin(),  test_idx.end(),  rng);

        Ntr = (int)train_idx.size();
        Nte = (int)test_idx.size();

        // train-only mean/std
        vector<float> mean_train(D, 0.f), std_train(D, 0.f);

        for (int j=0;j<D;++j){
            double sum=0.0; int cnt=0;
            for (int idx: train_idx){
                float v=feats_raw[idx][j];
                if (!isnan(v)){ sum+=v; cnt++; }
            }
            mean_train[j] = (cnt>0)? static_cast<float>(sum/cnt) : 0.f;

            double s2=0.0; int cnt2=0;
            for (int idx: train_idx){
                float v=feats_raw[idx][j];
                if (!isnan(v)){
                    double d=v-mean_train[j];
                    s2+=d*d; cnt2++;
                }
            }
            std_train[j] = (cnt2>1)? static_cast<float>(sqrt(s2/(cnt2-1))) : 1e-6f;
        }

        // build features with missingness flags
        const int F = 2*D;
        Xtr = Mat(Ntr, F, CV_32F); Ytr_i = Mat(Ntr, 1, CV_32S); Ytr_f = Mat(Ntr, 1, CV_32F);
        Xte = Mat(Nte, F, CV_32F); Yte_i = Mat(Nte, 1, CV_32S); Yte_f = Mat(Nte, 1, CV_32F);

        auto fill_row = [&](const vector<float>& src, Mat& X, int r){
            for (int j=0;j<D;++j){
                bool was_nan = isnan(src[j]);
                float val = was_nan ? mean_train[j] : src[j];
                X.at<float>(r, j)     = val;
                X.at<float>(r, D + j) = was_nan ? 1.f : 0.f;
            }
        };

        for (int i=0;i<Ntr;++i){
            int idx=train_idx[i];
            fill_row(feats_raw[idx], Xtr, i);
            int lab = class_to_idx[y[idx]];
            Ytr_i.at<int>(i,0)=lab; Ytr_f.at<float>(i,0)=(float)lab;
        }

        for (int i=0;i<Nte;++i){
            int idx=test_idx[i];
            fill_row(feats_raw[idx], Xte, i);
            int lab = class_to_idx[y[idx]];
            Yte_i.at<int>(i,0)=lab; Yte_f.at<float>(i,0)=(float)lab;
        }

        cout << "[INFO] Train=" << Ntr << " | Test=" << Nte
             << " | FeatDim (with flags)=" << Xtr.cols << "\n";

        // augmentation: balance to majority with gaussian jitter
        if (augment_on){
            vector<int> tr_count(K,0);
            for (int i=0;i<Ntr;++i) tr_count[Ytr_i.at<int>(i,0)]++;
            int target = *max_element(tr_count.begin(), tr_count.end());
            if (target>0){
                normal_distribution<float> gauss(0.f, 1.f);
                vector<int> need(K);
                for (int c=0;c<K;++c) need[c]=target - tr_count[c];

                vector<vector<int>> tr_idx_by_c(K);
                for (int i=0;i<Ntr;++i) tr_idx_by_c[Ytr_i.at<int>(i,0)].push_back(i);

                vector<Mat> X_chunks{Xtr};
                vector<Mat> Yf_chunks{Ytr_f};
                vector<Mat> Yi_chunks{Ytr_i};

                for (int c=0;c<K;++c){
                    int need_c=need[c];
                    if (need_c<=0 || tr_idx_by_c[c].empty()) continue;
                    Mat X_aug(need_c, Xtr.cols, CV_32F), Yf_aug(need_c,1,CV_32F), Yi_aug(need_c,1,CV_32S);

                    for (int r=0;r<need_c;++r){
                        int src_i = tr_idx_by_c[c][rng()%tr_idx_by_c[c].size()];
                        for (int j=0;j<Xtr.cols;++j) X_aug.at<float>(r,j)=Xtr.at<float>(src_i,j);

                        // jitter only on value dims (0..D-1)
                        for (int j=0;j<D;++j){
                            float s = std_train[j];
                            X_aug.at<float>(r,j) += (float)((aug_noise * s) * gauss(rng));
                        }
                        Yi_aug.at<int>(r,0)=c; Yf_aug.at<float>(r,0)=(float)c;
                    }
                    X_chunks.push_back(X_aug); Yf_chunks.push_back(Yf_aug); Yi_chunks.push_back(Yi_aug);
                }

                vconcat(X_chunks, Xtr);
                vconcat(Yf_chunks, Ytr_f);
                vconcat(Yi_chunks, Ytr_i);

                cout << "[INFO] Augmentation enabled. Balanced train size: " << Xtr.rows
                     << " (target per class=" << target << ")\n";
            }
        }
    }

    cout << "[INFO] Using threads (OpenCV): " << getNumThreads()
         << " (env OMP_NUM_THREADS=" << getenv("OMP_NUM_THREADS") << ")\n";

    // ----------------- model benchmarking timers -----------------
    double rf_train_ms=0, rf_infer_ms=0, rf_eval_ms=0;
    double knn_train_ms=0, knn_infer_ms=0, knn_eval_ms=0;
    double xgb_train_ms=0, xgb_infer_ms=0, xgb_eval_ms=0;

    // ---- (A) Random Forest
    cout << "[STEP] Training Random Forest...\n";
    Ptr<RTrees> rf = RTrees::create();
    rf->setMaxDepth(14);
    rf->setMinSampleCount(2);
    rf->setRegressionAccuracy(0.0f);
    rf->setUseSurrogates(false);
    rf->setMaxCategories(K);
    rf->setActiveVarCount(max(1, (int)floor(sqrt((double)Xtr.cols))));
    rf->setTermCriteria(TermCriteria(TermCriteria::MAX_ITER, 300, 0.0));

    {
        BenchBlock bb("rf_train", &rf_train_ms);
        rf->train(Xtr, ROW_SAMPLE, Ytr_i);
    }

    Mat pred_rf;
    {
        BenchBlock bb("rf_infer", &rf_infer_ms);
        rf->predict(Xte, pred_rf);
    }

    vector<int> ytrue_rf(Nte), ypred_rf(Nte);
    Metrics m_rf;
    {
        BenchBlock bb("rf_eval", &rf_eval_ms);
        for (int i=0;i<Nte;++i){
            ytrue_rf[i]=Yte_i.at<int>(i,0);
            ypred_rf[i]=(int)lround(pred_rf.at<float>(i,0));
        }
        m_rf = compute_metrics(ytrue_rf, ypred_rf, K);
    }

    // ---- (B) k-Nearest Neighbors
    cout << "[STEP] Training KNN (k=" << knn_k << ")...\n";
    Ptr<KNearest> knn = KNearest::create();
    knn->setDefaultK(knn_k);
    knn->setIsClassifier(true);

    {
        BenchBlock bb("knn_train", &knn_train_ms);
        knn->train(Xtr, ROW_SAMPLE, Ytr_f);
    }

    Mat pred_knn;
    {
        BenchBlock bb("knn_infer", &knn_infer_ms);
        knn->findNearest(Xte, knn_k, pred_knn);
    }

    vector<int> ytrue_knn(Nte), ypred_knn(Nte);
    Metrics m_knn;
    {
        BenchBlock bb("knn_eval", &knn_eval_ms);
        for (int i=0;i<Nte;++i){
            ytrue_knn[i]=Yte_i.at<int>(i,0);
            ypred_knn[i]=(int)lround(pred_knn.at<float>(i,0));
        }
        m_knn = compute_metrics(ytrue_knn, ypred_knn, K);
    }

    // ---- (C) XGBoost
    cout << "[STEP] Training XGBoost...\n";

    Mat Xtr_cont = Xtr.isContinuous()? Xtr : Xtr.clone();
    Mat Xte_cont = Xte.isContinuous()? Xte : Xte.clone();

    Mat Ytr_lbl; Ytr_i.convertTo(Ytr_lbl, CV_32F);
    Mat Yte_lbl; Yte_i.convertTo(Yte_lbl, CV_32F);

    DMatrixHandle dtrain{nullptr}, dtest{nullptr};
    XGB_CHECK(XGDMatrixCreateFromMat(
        reinterpret_cast<const float*>(Xtr_cont.ptr<float>(0)),
        static_cast<bst_ulong>(Xtr_cont.rows),
        static_cast<bst_ulong>(Xtr_cont.cols),
        /*missing*/ NAN, &dtrain), "XGDMatrixCreateFromMat(dtrain)");

    XGB_CHECK(XGDMatrixCreateFromMat(
        reinterpret_cast<const float*>(Xte_cont.ptr<float>(0)),
        static_cast<bst_ulong>(Xte_cont.rows),
        static_cast<bst_ulong>(Xte_cont.cols),
        /*missing*/ NAN, &dtest), "XGDMatrixCreateFromMat(dtest)");

    XGB_CHECK(XGDMatrixSetFloatInfo(dtrain, "label",
        reinterpret_cast<const float*>(Ytr_lbl.ptr<float>(0)),
        static_cast<bst_ulong>(Ytr_lbl.rows)), "SetFloatInfo(label train)");

    XGB_CHECK(XGDMatrixSetFloatInfo(dtest, "label",
        reinterpret_cast<const float*>(Yte_lbl.ptr<float>(0)),
        static_cast<bst_ulong>(Yte_lbl.rows)), "SetFloatInfo(label test)");

    BoosterHandle booster{nullptr};
    DMatrixHandle cache[2] = { dtrain, dtest };
    XGB_CHECK(XGBoosterCreate(cache, 2, &booster), "XGBoosterCreate");

    std::string nthread = std::to_string(std::max(1, threads));
    XGB_CHECK(XGBoosterSetParam(booster, "nthread", nthread.c_str()), "param nthread");
    XGB_CHECK(XGBoosterSetParam(booster, "max_depth", "6"), "param max_depth");
    XGB_CHECK(XGBoosterSetParam(booster, "eta", "0.1"), "param eta");
    XGB_CHECK(XGBoosterSetParam(booster, "subsample", "0.8"), "param subsample");
    XGB_CHECK(XGBoosterSetParam(booster, "colsample_bytree", "0.8"), "param colsample_bytree");
    XGB_CHECK(XGBoosterSetParam(booster, "tree_method", "hist"), "param tree_method");
    XGB_CHECK(XGBoosterSetParam(booster, "eval_metric", (K==2? "logloss" : "mlogloss")), "param eval_metric");

    if (K == 2){
        XGB_CHECK(XGBoosterSetParam(booster, "objective", "binary:logistic"), "param objective");
    } else {
        XGB_CHECK(XGBoosterSetParam(booster, "objective", "multi:softprob"), "param objective");
        std::string num_class = std::to_string(K);
        XGB_CHECK(XGBoosterSetParam(booster, "num_class", num_class.c_str()), "param num_class");
    }

    const int num_round = 200;
    {
        BenchBlock bb("xgb_train", &xgb_train_ms);
        for (int r=0; r<num_round; ++r){
            XGB_CHECK(XGBoosterUpdateOneIter(booster, r, dtrain), "UpdateOneIter");
        }
    }

    bst_ulong out_len = 0;
    const float* out = nullptr;
    {
        BenchBlock bb("xgb_infer", &xgb_infer_ms);
        XGB_CHECK(XGBoosterPredict(
            booster, dtest,
            0 /*option_mask*/, 0 /*ntree_limit*/, 0 /*training*/,
            &out_len, &out), "Predict");
    }

    vector<int> ytrue_xgb(Xte_cont.rows), ypred_xgb(Xte_cont.rows);
    Metrics m_xgb;
    {
        BenchBlock bb("xgb_eval", &xgb_eval_ms);

        for (int i=0;i<Xte_cont.rows;++i){
            ytrue_xgb[i] = Yte_i.at<int>(i,0);
            if (K == 2){
                float prob1 = out[i];
                ypred_xgb[i] = (prob1 >= 0.5f) ? 1 : 0;
            } else {
                int base = i*K;
                int argmax = 0; float best = out[base];
                for (int c=1;c<K;++c){
                    if (out[base+c] > best){ best = out[base+c]; argmax = c; }
                }
                ypred_xgb[i] = argmax;
            }
        }
        m_xgb = compute_metrics(ytrue_xgb, ypred_xgb, K);
    }

    XGB_CHECK(XGBoosterFree(booster), "BoosterFree");
    XGB_CHECK(XGDMatrixFree(dtrain), "DMatrixFree train");
    XGB_CHECK(XGDMatrixFree(dtest),  "DMatrixFree test");

    // ----------------- reporting -----------------
    cout << "\n====== Dataset ======\n";
    cout << "CSV: " << csv_path << "\n";
    cout << "Rows used: " << N << " (label-missing dropped: " << dropped_label << ")\n";
    cout << "Features (with flags): " << Xtr.cols << " | Classes: " << K << "\n";
    cout << "Train/Test: " << Xtr.rows << "/" << Nte << " (test_ratio=" << test_ratio << ")\n";
    cout << "Augmentation: " << (augment_on? "ON":"OFF")
         << "  noise=" << aug_noise << "  KNN-k=" << knn_k << "\n";

    print_metrics("Random Forest", rf_train_ms, rf_infer_ms, rf_eval_ms, m_rf);
    print_metrics("k-Nearest Neighbors", knn_train_ms, knn_infer_ms, knn_eval_ms, m_knn);
    print_metrics("XGBoost", xgb_train_ms, xgb_infer_ms, xgb_eval_ms, m_xgb);

    // ----------------- benchmark summary -----------------
    const auto program_t1 = clk::now();
    const double total_ms = ms_since(program_t0, program_t1);

    cout << "\n[BENCH] IO_MS                 = " << io_ms << "\n";
    cout << "[BENCH] PREPROCESS_MS         = " << preprocess_ms << "\n";
    cout << "[BENCH] RF_TRAIN_MS           = " << rf_train_ms << "\n";
    cout << "[BENCH] RF_INFER_MS           = " << rf_infer_ms << "\n";
    cout << "[BENCH] RF_EVAL_MS            = " << rf_eval_ms << "\n";
    cout << "[BENCH] KNN_TRAIN_MS          = " << knn_train_ms << "\n";
    cout << "[BENCH] KNN_INFER_MS          = " << knn_infer_ms << "\n";
    cout << "[BENCH] KNN_EVAL_MS           = " << knn_eval_ms << "\n";
    cout << "[BENCH] XGB_TRAIN_MS          = " << xgb_train_ms << "\n";
    cout << "[BENCH] XGB_INFER_MS          = " << xgb_infer_ms << "\n";
    cout << "[BENCH] XGB_EVAL_MS           = " << xgb_eval_ms << "\n";
    cout << "[BENCH] TOTAL_END_TO_END_MS   = " << total_ms << "\n";

    return 0;
}
