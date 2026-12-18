// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TRAINING_COMMON_VERSION_H_
#define ALBIREO_TRAINING_COMMON_VERSION_H_

// Version of the programs of Albireo-Training, compared by its update feed and by its installer
// over an installation. It moves on its own, apart from the version of Albireo: 0.2.0 from the
// ninth delivery of the MVP to the nineteenth, then one minor number per delivery from 0.7.0 for
// the twentieth, which the manifests of the programs in windows/ carry too (CMakeLists.txt checks).
#define ALBIREO_TRAINING_VERSION_MAJOR 0
#define ALBIREO_TRAINING_VERSION_MINOR 19
#define ALBIREO_TRAINING_VERSION_PATCH 0
#define ALBIREO_TRAINING_VERSION "0.19.0"

#define ALBIREO_TRAINING_PRODUCT_NAME "Albireo-Training"
#define ALBIREO_TRAINING_COPYRIGHT "Copyright (C) 2026 Cydral Technology, France"
// The website of the publisher and the repository of the sources, which the window About names.
#define ALBIREO_TRAINING_WEBSITE_URL "https://cydral-technology.eu"
#define ALBIREO_TRAINING_PROJECT_URL "https://github.com/Cydral/Dlib-Transformer-extensions"
/*
    What the component needs of Albireo, which its update feed announces with each version: the
    first version of Albireo whose local interface serves the models a distillation asks for
    (their downloads, their activation in a role and the requests of low priority), and the
    level of that interface. tools/publish_training.py writes them in the feed.
*/
#define ALBIREO_TRAINING_MIN_ALBIREO "1.0.29"
#define ALBIREO_TRAINING_INTEGRATION 1

/*
    The relay of the exchanges between the masters and their students, on the website: every
    connection of the component goes there and nowhere else.
*/
#define ALBIREO_TRAINING_RELAY_URL "https://cydral-technology.eu/api/training/v1/"
// The folder of the website where the versions of the component are published.
#define ALBIREO_TRAINING_DISTRIBUTION_URL "https://cydral-technology.eu/files/albireo-training/dist"

// The version of the protocol the messages carry; a message of another version is refused.
#define ALBIREO_TRAINING_PROTOCOL 1

#endif // ALBIREO_TRAINING_COMMON_VERSION_H_
