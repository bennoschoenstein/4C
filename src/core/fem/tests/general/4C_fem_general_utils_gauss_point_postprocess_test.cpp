// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#include <gtest/gtest.h>

#include "4C_fem_general_utils_gauss_point_postprocess.hpp"

#include "4C_linalg_serialdensematrix.hpp"
#include "4C_unittest_utils_assertions_test.hpp"
#include "4C_utils_exceptions.hpp"

#include <array>
#include <vector>

namespace
{
  using namespace FourC;

  // Two quantities at the four Gauss points of one element
  Core::LinAlg::SerialDenseMatrix make_gauss_point_data()
  {
    constexpr std::array<double, 4> first_quantity = {1.0, 2.0, 3.0, 4.0};
    constexpr std::array<double, 4> second_quantity = {10.0, 20.0, 30.0, 40.0};

    Core::LinAlg::SerialDenseMatrix gp_data(4, 2);
    for (int gp = 0; gp < 4; ++gp)
    {
      gp_data(gp, 0) = first_quantity[gp];
      gp_data(gp, 1) = second_quantity[gp];
    }
    return gp_data;
  }

  TEST(GaussPointPostprocessTest, WeightedAverageWithEqualWeightsIsPlainAverage)
  {
    const std::vector<double> gp_weights = {1.0, 1.0, 1.0, 1.0};

    const std::vector<double> weighted_average =
        Core::FE::evaluate_weighted_average_of_gauss_point_quantity(
            make_gauss_point_data(), gp_weights);

    // (1 + 2 + 3 + 4) / 4 = 2.5
    ASSERT_EQ(weighted_average.size(), 2);
    EXPECT_NEAR(weighted_average[0], 2.5, 1e-14);
    EXPECT_NEAR(weighted_average[1], 25.0, 1e-14);
  }

  TEST(GaussPointPostprocessTest, WeightedAverageWithUnequalWeights)
  {
    const std::vector<double> gp_weights = {4.0, 3.0, 2.0, 1.0};

    const std::vector<double> weighted_average =
        Core::FE::evaluate_weighted_average_of_gauss_point_quantity(
            make_gauss_point_data(), gp_weights);

    // (4 * 1 + 3 * 2 + 2 * 3 + 1 * 4) / (4 + 3 + 2 + 1) = 2
    ASSERT_EQ(weighted_average.size(), 2);
    EXPECT_NEAR(weighted_average[0], 2.0, 1e-14);
    EXPECT_NEAR(weighted_average[1], 20.0, 1e-14);
  }

  TEST(GaussPointPostprocessTest, WeightedAverageThrowsForWrongNumberOfWeights)
  {
    const std::vector<double> gp_weights = {1.0, 1.0, 1.0};

    FOUR_C_EXPECT_THROW_WITH_MESSAGE(Core::FE::evaluate_weighted_average_of_gauss_point_quantity(
                                         make_gauss_point_data(), gp_weights),
        Core::Exception, "Got data at 4 Gauss points, but 3 weights.");
  }

  TEST(GaussPointPostprocessTest, WeightedAverageThrowsForVanishingWeights)
  {
    const std::vector<double> gp_weights = {0.0, 0.0, 0.0, 0.0};

    FOUR_C_EXPECT_THROW_WITH_MESSAGE(Core::FE::evaluate_weighted_average_of_gauss_point_quantity(
                                         make_gauss_point_data(), gp_weights),
        Core::Exception, "The sum of the Gauss point weights must be positive");
  }
}  // namespace
