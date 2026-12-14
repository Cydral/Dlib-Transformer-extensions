// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_COMMON_BROWSER_STORAGE_H_
#define ALBIREO_COMMON_BROWSER_STORAGE_H_

#include <set>
#include <string>
#include <vector>

/*
    The storage that the browsers keep for the web application of Albireo: the IndexedDB database
    "albireo" and the copy of its records in the cache storage (web/js/store.js, web/js/backup.js), for
    each origin of the application, https://localhost, https://127.0.0.1 and https://[::1] at a port the
    service served.  The uninstaller deletes them with the data, in the profiles of the browsers of the
    Chromium family (Microsoft Edge, Google Chrome, Chromium, Brave, Vivaldi, Opera, Yandex) and of the
    Firefox family (Firefox, LibreWolf, Waterfox, Floorp, Zen) of each account.

    The functions find the folders of these origins by the names the browsers give them, and the ports
    of the origins whose storage holds what only the application writes: its copy "albireo-copy" in the
    cache storage, its database "albireo" in Firefox.  They read and list files, and delete nothing.
*/

namespace albireo
{
namespace browser_storage
{

    // The hosts of the origins of the web application, as the server accepts them (host/server.cpp).
    const std::vector<std::string>& local_hosts();

    /*!
        ensures
            - Returns the name Chromium gives to the storage of the origin https://host:port, its folders
              of IndexedDB taking it before ".indexeddb.leveldb": https_localhost_8443,
              https_127.0.0.1_8443, https_[__1]_8443, and the port 0 for the default port 443.
    !*/
    std::string chromium_identifier(const std::string& host, int port);

    /*!
        ensures
            - Returns the address of the origin https://host:port as the index of a cache storage of
              Chromium names it: https://localhost:8443/, https://localhost/ for the port 443.
    !*/
    std::string origin_address(const std::string& host, int port);

    /*!
        ensures
            - Returns the folder Firefox gives to the origin https://host:port in the repositories of its
              storage (storage/default...): https+++localhost+8443, https+++[++1]+8443, and
              https+++localhost for the port 443.  The folders of the containers add ^userContextId=n.
    !*/
    std::string firefox_folder(const std::string& host, int port);

    /*!
        ensures
            - Returns the part of the name of the file of an IndexedDB database that Firefox takes from
              the name of the database, after a number that hashes it: at most 21 of its characters,
              taken alternately from its start and from its end ("aolebri" for "albireo").
            - Returns an empty string for a name that holds other characters than letters, digits, "-",
              "." and "_", which Firefox escapes before it takes them.
    !*/
    std::string firefox_database_part(const std::string& name);

    /*!
        ensures
            - Returns the ports from 1 to 65535 that text lists, separated by commas, as the database of
              the service records them ("served_ports").
    !*/
    std::set<int> parse_ports(const std::string& text);

    /*!
        ensures
            - Returns text with port added at its end when it does not list it yet.
    !*/
    std::string add_port(const std::string& text, int port);

    /*!
        ensures
            - Returns true when name is the folder of a local origin of Firefox: https+++ followed by
              one of local_hosts() and its port, with or without the suffix of a container (^...).
              host and port then receive its host and its port, 443 without one.
    !*/
    bool parse_firefox_folder(const std::string& name, std::string& host, int& port);

    /*!
        ensures
            - Returns the ports of the local origins that the index of a cache storage of Chromium
              (index.txt) names, each address followed by "/": https://localhost:8443/ gives 8443.
    !*/
    std::set<int> indexed_ports(const std::string& index);

    struct profile
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                A profile of a browser: its name, as the uninstaller shows it, its folder, and the
                family of the browser.
        !*/
        std::string browser;
        std::string folder;
        bool firefox = false;
    };

    /*!
        ensures
            - Returns the profiles of the browsers that the folders of the application data of an
              account hold: local_data (AppData\Local) for the browsers of the Chromium family, roaming_data
              (AppData\Roaming) for Opera and for the browsers of the Firefox family.  A profile of the
              Chromium family holds a folder IndexedDB or Service Worker, one of the Firefox family a
              folder storage; the profiles of Firefox come from its folder Profiles and from the paths of
              its profiles.ini.
    !*/
    std::vector<profile> find_profiles(const std::string& local_data, const std::string& roaming_data);

    /*!
        ensures
            - Returns the ports of the local origins whose storage, in the profile p, holds what only the
              web application of Albireo writes: in Chromium, a cache storage named "albireo-copy" in the
              index of the origin; in Firefox, the file of the database "albireo" in the folder idb of the
              origin, or "albireo-copy" in its cache.
    !*/
    std::set<int> marked_ports(const profile& p);

    /*!
        ensures
            - Returns the folders of the storage of the local origins at the ports given in the profile p:
              the entries of the folder IndexedDB named after the origin and the folders of its cache
              storage in Chromium, the folders of the origin in the repositories of the storage of Firefox.
    !*/
    std::vector<std::string> find_storage(const profile& p, const std::set<int>& ports);

}
}

#endif // ALBIREO_COMMON_BROWSER_STORAGE_H_
