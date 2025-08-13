#pragma once
#include "hnswlib.h"
#include <vector>
#include <cstdint>

namespace hnswlib {

    inline std::vector<uint8_t>& getBitCountLookup() {
        static std::vector<uint8_t> bitCountLookup(256, 0);
        static bool initialized = false;
        if (!initialized) {
            std::cerr << "Initializing Bit Count Lookup" << std::endl;
            for (int i = 0; i < 256; ++i) {
                // Directly compute the number of set bits in 'i' without using 'getBitCountLookup'
                uint8_t count = 0;
                for (int j = i; j; j >>= 1) {
                    count += j & 1;
                }
                bitCountLookup[i] = count;
            }
            initialized = true;
        }
        return bitCountLookup;
    }


    /**
     * For a given loop unrolling factor K, distance type dist_t, and data type data_t,
     * calculate the Hamming distance between two vectors.
     * The compiler should automatically do the loop unrolling for us here and vectorize as appropriate.
     */    
    template<typename dist_t, typename data_t = dist_t, int K = 1>
    static dist_t
    TanimotoFast(const void *__restrict pVect1, const void *__restrict pVect2, const void *__restrict qty_ptr) {
        size_t qty = *((size_t *) qty_ptr);
        dist_t res = 0;
        data_t *a = (data_t *) pVect1;
        data_t *b = (data_t *) pVect2;

        qty = qty / K;

        size_t common = 0;
        size_t sum1 = 100;
        size_t sum2 = 100;

        for (size_t i = 0; i < qty; i++) {
            for (size_t j = 0; j < K; j++) {
                const size_t index = (i * K) + j;
                const unsigned char _a = a[index];
                const unsigned char _b = b[index];

                common += getBitCountLookup()[_a & _b];
                // sum1 += getBitCountLookup()[_a];
                // sum2 += getBitCountLookup()[_b];
            }
        }
        
        if ((sum1 == 0) && (sum2 == 0))
            return 1.0;

        // Calculate Tanimoto coefficient
        dist_t tanimoto = (dist_t) common / (sum1 + sum2 - common);

        // Calculate Tanimoto distance
        dist_t tanimoto_distance = 1.0 - tanimoto;
        
        res += tanimoto_distance;
        
        return (res);
    }
    

    template<typename dist_t, typename data_t = dist_t, int K>
    static dist_t
    TanimotoFastAtLeast(const void *__restrict pVect1, const void *__restrict pVect2, const void *__restrict qty_ptr) {
        size_t k = K;
        size_t remainder = *((size_t *) qty_ptr) - K;

        data_t *a = (data_t *) pVect1;
        data_t *b = (data_t *) pVect2;

        return TanimotoFast<dist_t, data_t, K>(a, b, &k)
             + TanimotoFast<dist_t, data_t, 1>(a + K, b + K, &remainder);
    }

// #if defined(USE_AVX512)

//     // Favor using AVX512 if available.
//     static float
//     HammingSIMD16Ext(const void *pVect1v, const void *pVect2v, const void *qty_ptr) {
//         float *pVect1 = (float *) pVect1v;
//         float *pVect2 = (float *) pVect2v;
//         size_t qty = *((size_t *) qty_ptr);
//         float PORTABLE_ALIGN64 TmpRes[16];
//         size_t qty16 = qty >> 4;

//         const float *pEnd1 = pVect1 + (qty16 << 4);

//         __m512 diff, v1, v2;
//         __m512 sum = _mm512_set1_ps(0);

//         while (pVect1 < pEnd1) {
//             v1 = _mm512_loadu_ps(pVect1);
//             pVect1 += 16;
//             v2 = _mm512_loadu_ps(pVect2);
//             pVect2 += 16;
//             diff = _mm512_sub_ps(v1, v2);
//             // sum = _mm512_fmadd_ps(diff, diff, sum);
//             sum = _mm512_add_ps(sum, _mm512_mul_ps(diff, diff));
//         }

//         _mm512_store_ps(TmpRes, sum);
//         float res = TmpRes[0] + TmpRes[1] + TmpRes[2] + TmpRes[3] + TmpRes[4] + TmpRes[5] + TmpRes[6] +
//                 TmpRes[7] + TmpRes[8] + TmpRes[9] + TmpRes[10] + TmpRes[11] + TmpRes[12] +
//                 TmpRes[13] + TmpRes[14] + TmpRes[15];

//         return (res);
// }

// #elif defined(USE_AVX)

//     // Favor using AVX if available.
//     static float
//     HammingSIMD16Ext(const void *pVect1v, const void *pVect2v, const void *qty_ptr) {
//         float *pVect1 = (float *) pVect1v;
//         float *pVect2 = (float *) pVect2v;
//         size_t qty = *((size_t *) qty_ptr);
//         float PORTABLE_ALIGN32 TmpRes[8];
//         size_t qty16 = qty >> 4;

//         const float *pEnd1 = pVect1 + (qty16 << 4);

//         __m256 diff, v1, v2;
//         __m256 sum = _mm256_set1_ps(0);

//         while (pVect1 < pEnd1) {
//             v1 = _mm256_loadu_ps(pVect1);
//             pVect1 += 8;
//             v2 = _mm256_loadu_ps(pVect2);
//             pVect2 += 8;
//             diff = _mm256_sub_ps(v1, v2);
//             sum = _mm256_add_ps(sum, _mm256_mul_ps(diff, diff));

//             v1 = _mm256_loadu_ps(pVect1);
//             pVect1 += 8;
//             v2 = _mm256_loadu_ps(pVect2);
//             pVect2 += 8;
//             diff = _mm256_sub_ps(v1, v2);
//             sum = _mm256_add_ps(sum, _mm256_mul_ps(diff, diff));
//         }

//         _mm256_store_ps(TmpRes, sum);
//         return TmpRes[0] + TmpRes[1] + TmpRes[2] + TmpRes[3] + TmpRes[4] + TmpRes[5] + TmpRes[6] + TmpRes[7];
//     }

// #elif defined(USE_SSE)

//     static float
//     HammingSIMD16Ext(const void *pVect1v, const void *pVect2v, const void *qty_ptr) {
//         float *pVect1 = (float *) pVect1v;
//         float *pVect2 = (float *) pVect2v;
//         size_t qty = *((size_t *) qty_ptr);
//         float PORTABLE_ALIGN32 TmpRes[8];
//         size_t qty16 = qty >> 4;

//         const float *pEnd1 = pVect1 + (qty16 << 4);

//         __m128 diff, v1, v2;
//         __m128 sum = _mm_set1_ps(0);

//         while (pVect1 < pEnd1) {
//             //_mm_prefetch((char*)(pVect2 + 16), _MM_HINT_T0);
//             v1 = _mm_loadu_ps(pVect1);
//             pVect1 += 4;
//             v2 = _mm_loadu_ps(pVect2);
//             pVect2 += 4;
//             diff = _mm_sub_ps(v1, v2);
//             sum = _mm_add_ps(sum, _mm_mul_ps(diff, diff));

//             v1 = _mm_loadu_ps(pVect1);
//             pVect1 += 4;
//             v2 = _mm_loadu_ps(pVect2);
//             pVect2 += 4;
//             diff = _mm_sub_ps(v1, v2);
//             sum = _mm_add_ps(sum, _mm_mul_ps(diff, diff));

//             v1 = _mm_loadu_ps(pVect1);
//             pVect1 += 4;
//             v2 = _mm_loadu_ps(pVect2);
//             pVect2 += 4;
//             diff = _mm_sub_ps(v1, v2);
//             sum = _mm_add_ps(sum, _mm_mul_ps(diff, diff));

//             v1 = _mm_loadu_ps(pVect1);
//             pVect1 += 4;
//             v2 = _mm_loadu_ps(pVect2);
//             pVect2 += 4;
//             diff = _mm_sub_ps(v1, v2);
//             sum = _mm_add_ps(sum, _mm_mul_ps(diff, diff));
//         }

//         _mm_store_ps(TmpRes, sum);
//         return TmpRes[0] + TmpRes[1] + TmpRes[2] + TmpRes[3];
//     }
// #endif

// #if defined(USE_SSE) || defined(USE_AVX) || defined(USE_AVX512)
//     static float
//     HammingSIMD16ExtResiduals(const void *pVect1v, const void *pVect2v, const void *qty_ptr) {
//         size_t qty = *((size_t *) qty_ptr);
//         size_t qty16 = qty >> 4 << 4;
//         float res = HammingSIMD16Ext(pVect1v, pVect2v, &qty16);
//         float *pVect1 = (float *) pVect1v + qty16;
//         float *pVect2 = (float *) pVect2v + qty16;

//         size_t qty_left = qty - qty16;
//         float res_tail = Hamming<float, float>(pVect1, pVect2, &qty_left);
//         return (res + res_tail);
//     }
// #endif


// #ifdef USE_SSE
//     static float
//     HammingSIMD4Ext(const void *pVect1v, const void *pVect2v, const void *qty_ptr) {
//         float PORTABLE_ALIGN32 TmpRes[8];
//         float *pVect1 = (float *) pVect1v;
//         float *pVect2 = (float *) pVect2v;
//         size_t qty = *((size_t *) qty_ptr);


//         size_t qty4 = qty >> 2;

//         const float *pEnd1 = pVect1 + (qty4 << 2);

//         __m128 diff, v1, v2;
//         __m128 sum = _mm_set1_ps(0);

//         while (pVect1 < pEnd1) {
//             v1 = _mm_loadu_ps(pVect1);
//             pVect1 += 4;
//             v2 = _mm_loadu_ps(pVect2);
//             pVect2 += 4;
//             diff = _mm_sub_ps(v1, v2);
//             sum = _mm_add_ps(sum, _mm_mul_ps(diff, diff));
//         }
//         _mm_store_ps(TmpRes, sum);
//         return TmpRes[0] + TmpRes[1] + TmpRes[2] + TmpRes[3];
//     }

//     static float
//     HammingSIMD4ExtResiduals(const void *pVect1v, const void *pVect2v, const void *qty_ptr) {
//         size_t qty = *((size_t *) qty_ptr);
//         size_t qty4 = qty >> 2 << 2;

//         float res = HammingSIMD4Ext(pVect1v, pVect2v, &qty4);
//         size_t qty_left = qty - qty4;

//         float *pVect1 = (float *) pVect1v + qty4;
//         float *pVect2 = (float *) pVect2v + qty4;
//         float res_tail = Hamming<float, float>(pVect1, pVect2, &qty_left);

//         return (res + res_tail);
//     }
// #endif

    template <typename dist_t, typename data_t = dist_t>
    class TanimotoSpaceFast : public SpaceInterface<dist_t> {
        DISTFUNC<dist_t> fstdistfunc_;
        size_t data_size_;
        size_t dim_;
    public:
        TanimotoSpaceFast(size_t dim) : dim_(dim), data_size_(dim * sizeof(data_t)) {
            if (dim % 128 == 0)
                fstdistfunc_ = TanimotoFast<dist_t, data_t, 128>;
            else if (dim % 64 == 0)
                fstdistfunc_ = TanimotoFast<dist_t, data_t, 64>;
            else if (dim % 32 == 0)
                fstdistfunc_ = TanimotoFast<dist_t, data_t, 32>;
            else if (dim % 16 == 0)
                fstdistfunc_ = TanimotoFast<dist_t, data_t, 16>;
            else if (dim % 8 == 0)
                fstdistfunc_ = TanimotoFast<dist_t, data_t, 8>;
            else if (dim % 4 == 0)
                fstdistfunc_ = TanimotoFast<dist_t, data_t, 4>;

            else if (dim > 128)
                fstdistfunc_ = TanimotoFastAtLeast<dist_t, data_t, 128>;            
            else if (dim > 64)
                fstdistfunc_ = TanimotoFastAtLeast<dist_t, data_t, 64>;
            else if (dim > 32)
                fstdistfunc_ = TanimotoFastAtLeast<dist_t, data_t, 32>;
            else if (dim > 16)
                fstdistfunc_ = TanimotoFastAtLeast<dist_t, data_t, 16>;
            else if (dim > 8)
                fstdistfunc_ = TanimotoFastAtLeast<dist_t, data_t, 8>;
            else if (dim > 4)
                fstdistfunc_ = TanimotoFastAtLeast<dist_t, data_t, 4>;
            else
                fstdistfunc_ = TanimotoFast<dist_t, data_t>;
        }

        size_t get_data_size() {
            return data_size_;
        }

        DISTFUNC<dist_t> get_dist_func() {
            return fstdistfunc_;
        }

        void *get_dist_func_param() {
            return &dim_;
        }

        ~TanimotoSpaceFast() {}
    };

//     template<> HammingSpace<float, float>::HammingSpace(size_t dim) : dim_(dim), data_size_(dim * sizeof(float)) {
//         fstdistfunc_ = Hamming<float, float>;
//     #if defined(USE_SSE) || defined(USE_AVX) || defined(USE_AVX512)
//         if (dim % 16 == 0)
//             fstdistfunc_ = HammingSIMD16Ext;
//         else if (dim % 4 == 0)
//             fstdistfunc_ = HammingSIMD4Ext;
//         else if (dim > 16)
//             fstdistfunc_ = HammingSIMD16ExtResiduals;
//         else if (dim > 4)
//             fstdistfunc_ = HammingSIMD4ExtResiduals;
//     #endif
//     }
}
