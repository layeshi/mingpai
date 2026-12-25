#pragma once
#include "b15_completions.hpp"
namespace mingju::regional::balance::completions {
#include "scShapesJoint.inc"
#include "csShapesJoint.inc"
struct Risk {
    bool informed = false;
    float hit = 0, extra = 0, multiple = 0, large = 0;
};
inline Risk predict(const View &v, const string &op) {
    auto input = features(v, parse(op.substr(5)));
    bool sc = v.lack[v.seat] >= 0;
    auto y = sc ? utility<192>(input, scShapesJoint) : utility<192>(input, csShapesJoint);
    for (int i = 0; i < 6; i++)
        y[i] = 1.f / (1.f + std::exp(-y[i]));
    return {bool(input[23] || input[83] || input[143]), y[0], sc ? y[1] + 2 * y[2] + y[5] : 5 * y[1],
            y[5], y[1]};
}
inline float cost(int mode, const Risk &r, bool sc, float old, float extra, bool paid) {
    float diff = r.hit - old, high = r.extra - extra;
    float first = paid ? 0.f : 1.f;
    float correction = (1 + (sc ? 4.5f : 2.3f) * first) * diff + high;
    switch (mode) {
    case 1:
        return .5f * correction;
    case 2:
        return correction;
    case 3:
        return .7f * correction + .65f * first * r.hit;
    case 4:
        return .45f * correction + first * r.hit + .25f * r.extra;
    case 5:
        return r.informed ? correction : 0;
    case 6:
        return r.informed ? .7f * correction + first * r.hit : 0;
    case 7:
        return r.informed ? .55f * correction + first * .45f * r.hit : .3f * first * r.hit;
    case 8:
        return r.informed ? high + 1.5f * first * diff + .4f * r.extra : 0;
    case 9:
        return r.informed ? .5f * correction + .5f * first * r.hit + .75f * r.extra
                          : .4f * first * r.hit;
    }
    return 0;
}
} // namespace mingju::regional::balance::completions
