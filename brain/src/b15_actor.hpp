#pragma once
#include "b15.hpp"
#include "b15_legal.hpp"
namespace mingju::regional::actor {
#include "csActor.inc"
#include "csActorRL.inc"
#include "csActorRL2.inc"
#include "csActorRL4.inc"
#include "csActorRL8.inc"
#include "csActorPair1.inc"
#include "csActorPair4.inc"
#include "csAdaptive2.inc"
#include "csAdaptive4.inc"
#include "csAdaptive6.inc"
#include "csDistinct2.inc"
#include "csDistinct4.inc"
inline bool enabled(const Balance &w) {
    return (w[23] >= 781 && w[23] <= 787) || (w[23] >= 817 && w[23] <= 819) ||
           w[23] == 844 || w[23] == 845;
}
inline array<float, 8> forward(const Features &x, int version) {
    if (version == 781)
        return balance::utility<224>(x, csActor);
    if (version == 782)
        return balance::utility<224>(x, csActorRL);
    if (version == 783)
        return balance::utility<224>(x, csActorRL2);
    if (version == 784)
        return balance::utility<224>(x, csActorRL4);
    if (version == 785)
        return balance::utility<224>(x, csActorRL8);
    if (version == 786)
        return balance::utility<224>(x, csActorPair1);
    if (version == 787)
        return balance::utility<224>(x, csActorPair4);
    if (version == 817)
        return balance::utility<224>(x, csAdaptive2);
    if (version == 818)
        return balance::utility<224>(x, csAdaptive4);
    if (version == 819)
        return balance::utility<224>(x, csAdaptive6);
    if (version == 844)
        return balance::utility<224>(x, csDistinct2);
    if (version == 845)
        return balance::utility<224>(x, csDistinct4);
    throw std::logic_error("actor version");
}
inline string pick(const View &v, const vector<Features> &rows, int version) {
    size_t best = 0;
    float high = -1.e30f;
    for (size_t j = 0; j < rows.size(); j++) {
        float score = forward(rows[j], version)[0];
        if (!std::isfinite(score))
            throw std::logic_error("nonfinite policy");
        if (score > high) {
            best = j;
            high = score;
        }
    }
    return v.legal.at(best);
}
inline string play(const View &v, int version) {
    if (v.legal.size() == 1)
        return v.legal.front();
    return pick(v, Observation(v).choices(), version);
}
} // namespace mingju::regional::actor
