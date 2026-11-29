// Copyright (C) 2026 Cydral Technology (cydraltechnology@gmail.com)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TRAINING_COMMON_VERSION_H_
#define ALBIREO_TRAINING_COMMON_VERSION_H_

// Version of the programs of Albireo-Training, compared by its update feed and by its installer
// over an installation. It moves on its own, apart from the version of Albireo.
#define ALBIREO_TRAINING_VERSION_MAJOR 0
#define ALBIREO_TRAINING_VERSION_MINOR 1
#define ALBIREO_TRAINING_VERSION_PATCH 0
#define ALBIREO_TRAINING_VERSION "0.1.0"

#define ALBIREO_TRAINING_PRODUCT_NAME "Albireo-Training"
#define ALBIREO_TRAINING_COPYRIGHT "Copyright (C) 2026 Cydral Technology, France"
#define ALBIREO_TRAINING_WEBSITE_URL "https://www.cydral-technology.eu"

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
