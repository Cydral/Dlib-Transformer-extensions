// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#undef DLIB_PII_DETECTOR_ABSTRACT_H_
#ifdef DLIB_PII_DETECTOR_ABSTRACT_H_

#include <functional>
#include <string>
#include <vector>
#include "pii_types_abstract.h"
#include "date_formats_abstract.h"

namespace dlib
{

// ----------------------------------------------------------------------------------------

    struct pii_imposed_term
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                A term that a detector always reports, with its type, before any other
                reading of the text: the name of a project, of a contract, of a client or of
                an organisation that the other channels do not know.

                text           - the term; its words and numbers are what a text must hold
                type           - the type reported for each of its occurrences
                case_sensitive - when true, the case and the accents of each word must match;
                                 when false, both are ignored ("Societe Generale" matches
                                 "Société Générale" and "SOCIÉTÉ GÉNÉRALE")
        !*/
        std::string text;
        pii_type type = pii_type::organization;
        bool case_sensitive = false;
    };

    struct pii_detector_options
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                The configuration of a pii_detector.

                types             - the categories reported; a value of another type is
                                    left in place
                date_order        - how numeric dates such as 03/04/2026 are read
                profile_urls_only - when true, a web address is reported only if it is
                                    personal data: a profile on a social network, its
                                    scheme written or not ("linkedin.com/in/jdupont"), an
                                    address holding an e-mail address, credentials or an
                                    IP address, or a word of a name or of an e-mail
                                    address seen in the document. The other addresses
                                    are protected: nothing inside them is reported, so
                                    that a link to a public page keeps working. When
                                    false, every web address is reported.
                public_bodies     - when true, administrations, courts, social security
                                    bodies and regulators of France and of many other
                                    countries are reported as organisations: acronyms ("la
                                    CAF", "HMRC", "DGFiP", "BAMF"), names of their own
                                    ("France Travail", "Home Office", "Agenzia delle
                                    Entrate", "Bundesagentur für Arbeit"), a head noun with
                                    what the body does or where it sits ("Tribunal
                                    judiciaire de Rennes", "Sous-préfecture de Brest",
                                    "Leeds Crown Court", "Town of Vancouver"), and the
                                    branch of a national body with its place ("Agence
                                    France Travail d'Arras", "the Leeds Jobcentre Plus").
                                    A head noun alone ("la préfecture"), a branch named by
                                    its place only ("l'agence de Lyon"), a diplomatic post
                                    named by its country ("the embassy of Spain"), the
                                    councils of an organisation ("la Direction financière",
                                    "the Steering Group") and the label of a number
                                    ("numéro de Sécurité sociale") stay readable.
                imposed_terms     - the terms always reported (pii_imposed_term), above
                                    every other channel; a term of a type left out of
                                    types is ignored, and so is a term without a letter
                                    or a digit. The parts of an organisation found
                                    around a term are reported as organisations, except
                                    those made only of the words that its tag writes as
                                    they are (legal forms, head nouns such as "Groupe",
                                    particles): "Groupe" stays in the text before the
                                    term of "Groupe Zorvane".
                min_confidence    - the confidence, from 0 to 1, that a span read by a
                                    recognizer (add_recognizer()) needs, above the one
                                    the recognizer asks: a span read with less is left
                                    out, its words open to the rules, and a piece of a
                                    name so left out leaves the other pieces of the name
                                    reported. attach_pii_recognizers() combines the two
                                    recognizers above it. A secret keeps the confidence
                                    of its recognizer, a secret left readable costing
                                    more than a word replaced. The values that the rules
                                    find keep their own confidence, and so do the
                                    imposed terms. 0, the default, leaves the
                                    recognizers their own confidence.
        !*/
        std::vector<pii_type> types = all_pii_types();
        numeric_date_order date_order = numeric_date_order::day_month_year;
        bool profile_urls_only = true;
        bool public_bodies = true;
        std::vector<pii_imposed_term> imposed_terms;
        double min_confidence = 0;
    };

    struct detection_context
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                What the document structure says about a text unit before its words are
                read.

                forced - the unit is a value of this type as a whole: a document author
                         in the metadata, a comment author, a cell of a column whose
                         header is "Nom" or "E-mail". A unit forced to title, gender or
                         nationality is reported only when its value belongs to the
                         vocabulary of that type, so that a column headed "Titre" holding
                         "Rapport annuel" stays readable.
                label  - the unit follows a field label of this type, typically the
                         neighbouring table cell ("Nom" | "DUPONT").
        !*/
        pii_type forced = pii_type::none;
        pii_type label = pii_type::none;
    };

    struct pii_pattern
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                A regular expression added to a detector with add_pattern(), for the
                identifiers specific to an organisation: employee numbers, file
                references, internal account codes.

                type        - the type reported for a match
                regex       - an ECMAScript regular expression (std::regex), matched on
                              the UTF-8 bytes of each line
                confidence  - the confidence reported for a match
                ignore_case - match without regard to case
                group       - the capture group reported, 0 for the whole match, so that
                              "badge\s*:\s*([A-Z0-9-]+)" reports the code alone
                check       - "" or a check the match must pass: "luhn" (on its digits) or
                              "iban" (ISO 13616 mod 97 on its letters, in capitals, and
                              its digits)
        !*/
        pii_type type = pii_type::identifier;
        std::string regex;
        double confidence = 0.9;
        bool ignore_case = false;
        unsigned long group = 0;
        std::string check;
    };

    typedef std::function<std::vector<pii_span>(const std::string& text)> pii_recognizer;
    /*!
        A learned recognizer, such as pii_sequence_tagger::find() or pii_span_model::find():
        given a UTF-8 text, it returns the spans it finds, with byte offsets, a label or a
        type, and a confidence.
    !*/

// ----------------------------------------------------------------------------------------

    class pii_detector
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                Finds personal data, and the secrets that open an access, in UTF-8 text in
                French, English, Italian, Spanish and German.

                Five channels contribute candidates. Each candidate takes the priority of
                its type, the types of the validated scanners above names, places and
                organisations, plus a bonus of its channel; overlaps are resolved by
                priority, then length, then position. Forced values and the user patterns
                come first, then the validated scanners; within a type, the user terms and
                the confident learned spans come before the labelled values and the
                linguistic rules. The imposed terms of the options (pii_imposed_term)
                outrank every channel. Typographic spaces read as spaces and
                invisible marks (soft hyphens, zero width spaces) are skipped, so that
                they hide no value; offsets always point into the original bytes.

                1. Validated scanners. E-mail addresses (internationalized ones
                   included), web addresses, IPv4 and IPv6 addresses (IPv4-mapped
                   forms included), MAC addresses, phone numbers, IBAN (country length
                   and mod 97), payment cards (Luhn, issuer lengths and prefixes), NIR
                   (control key), SIREN and SIRET (Luhn), license plates, dates, GPS
                   coordinates (decimal or degrees, minutes and seconds), IMEI, ICCID
                   and IMSI numbers, UUIDs, vehicle identification numbers, French bank
                   details (RIB key), tax and passport numbers, and the national numbers
                   of about forty countries: Belgium, Spain (DNI, NIE, the social
                   security number NUSS written in its groups, "47/01838264/00", or after
                   its label), Italy (codice fiscale), the United Kingdom (NINO, NHS after
                   its label or "patient number"), the United States (SSN,
                   ITIN), Switzerland (AVS), Luxembourg, the Netherlands (BSN), Germany
                   (Steuer-IdNr), Austria, Poland (PESEL), Portugal (NIF), Czechia,
                   Denmark, Finland, Sweden, Norway, Iceland, Ireland (PPSN), Romania,
                   Bulgaria, Croatia, Estonia and Lithuania, Slovenia, Greece, Canada
                   (SIN), Quebec (RAMQ), Brazil (CPF), Argentina, Chile, Mexico (CURP),
                   India (Aadhaar), China, Japan, Korea, Turkey, Israel, South Africa,
                   Australia (TFN) and the Maghreb (CIN, NIN), the VAT numbers of Italy
                   (partita IVA), Spain (CIF), Germany (USt-IdNr.), France and the United
                   Kingdom, and the plates of Italy, Spain, Germany and the United Kingdom
                   after the word of a plate, of a vehicle or a make of car ("Ford Fiesta,
                   YD68 KWP", "matrícula 4821 LKV", "Der Wagen (HH-LA 2307)"). Each value is accepted
                   only when its check digits verify, or after the label that announces
                   it for the numbers that have none (RAMQ, CIN, NIN); a number whose
                   check leaves one chance in ten or eleven also needs its label ("BSN",
                   "PESEL", "CPR-nr."), as do phone numbers outside the French, Italian,
                   Spanish, German and international layouts, social handles, pre-2009
                   French plates
                   and the references of files, customers, contracts, claims, invoices,
                   requests, applications, permits or asset tags ("dossier n° 2024-00123",
                   reference "B4694342", "Ref: 2476486", "pratica n. 2025/0041736",
                   "expediente 2024-0871", "Aktenzeichen 2511-004712"), the numbers of doctors
                   and of their practices after their labels ("LANR 384712903", "BSNR
                   563910482", "GMC 7419286", "RPPS", "ADELI", "colegiado") and the number of
                   a member of a regulated profession after its board ("Iscrizione Ordine dei
                   Medici di Bologna n. 15873", "Colegio Oficial de Médicos de Valladolid,
                   n.º de colegiado 474712345"), a file name
                   excepted, a value after such a cue or a number sign being no phone
                   number ("Polizza n. 0471/882331"); a reference
                   that carries a year between capitals and digits needs none, since its
                   year would also tell how far the dates moved ("INC-2026-0147"). A cue is a
                   whole word: "SIM" is not found in "Simon", nor "tel" in "hotel"; a cue
                   written with a final '*' in this implementation is a prefix ("tél." and
                   "téléphone"). These scanners work in time linear in the length of the
                   text. Dates are those of find_dates(): complete dates in the five
                   languages ("3 aprile 2024", "5 de mayo de 2024", "12. März 2024"), a
                   month with its year ("mars 2022", "03/2022", "marzo de 2022", the end
                   of validity of a card in two figures after its words, "expiry date
                   07/29", "scadenza 07/29", "gültig bis 07/29") and a
                   year that dates a fact ("en 2019",
                   "depuis 2021", the years of a CV line), since a month or a year left in
                   clear would tell how far the protected dates moved; a date that names a
                   street ("rue du 18 Juin 1940") belongs to the address, the numbers of a
                   Japanese address are no date ("1-29-17 Gion"), and a date after a phone cue
                   stays a date ("entretien téléphonique du 16-02-2027").

                2. Linguistic evidence. Person names are scored from civilities and titles
                   (M., Mme, Dr, Sig.ra, Sra., D., Herrn), field labels ("Nom :", "Signé
                   par", "Cognome:", "Nachname:"), the first-name lexicon
                   (given names from all regions of the world, their short forms, nicknames
                   and stage names), shape (Jean DUPONT, Amadou BA), surrounding cues ("né
                   le", "épouse", "je soussigné") and the document lexicon; particles ("M. Le
                   Goff", "M. de La Guen", "LE FLOC'H Yann"), apostrophe forms ("N'Diaye",
                   "O'Connor") and the end of a word after an apostrophe (the Breton "c'h" of
                   "Le Floc'h" and "Penmarc'h", "Prud'homme") belong to the name or the
                   place, an English possessive does not ("Martin's"), nor do a professional
                   title (Dr, Maître) and a greeting ("Salut Murat"). A nickname, a stage
                   name or a pen name announced by its cue is a person too ("Jean Dupont, dit
                   « Jojo »", "surnommée Mimi", "a.k.a. 'Smithy'", "sous le pseudonyme de
                   Vernon Sullivan"), while reported speech stays readable ("Il a dit
                   « bonjour »"). Organisations come from legal forms before or after the
                   name ("SAS Iroise", "Dupont Conseil SAS", "Bauer Logistik GmbH", forms
                   written with their periods, after a comma too: "Bianchi Costruzioni
                   S.r.l.", "Construcciones Duero, S.A."), head nouns ("Cabinet Martin",
                   "Universidad de Sevilla"), with the adjectives that qualify them ("Hôpital
                   privé des Glénan", "Centre hospitalier de Brest", "Auto-école du Steir",
                   above the place they hold), sector words after a name ("Zorvane Finance",
                   "Ulmeo Seguros"), partners ("Martin et Fils"), public body names, and
                   about two thousand organisations of all countries known by their own name
                   ("Airbus", "Johnson & Johnson", "La Banque postale"), their ampersand
                   written as a conjunction too ("Marks and Spencer", "Ernst und Young"), with
                   a legal form, a trade, a country or the division of a group after them
                   ("AXA France", "Veolia Water", "Enel Green Power"); such a name followed by
                   another capitalized word is a product or a longer name and is left to the
                   other channels ("Microsoft Teams", "Airbus A320"). Products, applications
                   and the intergovernmental organisations of the United Nations system are
                   left out of that table. "La société", "die Firma", "la empresa"
                   introduce a name and stay outside it, and a German public body takes the
                   place written after it ("Finanzamt Köln"). Laws, regulations and
                   standards in capitals ("RGPD", "DSGVO", "LOPDGDD", "NIS2", "ISO 27001",
                   "DORA" next to another one or after a word that announces it) are never
                   a person, a place or an organisation, whoever reads them so. Addresses
                   come from street types, and in other countries from the
                   types written before, after or at the end of the name when the house
                   number follows it ("ul. Długa 5", "Calle Sol, 86", "Kossuth Lajos utca
                   16", "Hauptstraße 12", with the Spanish floor and door and "s/n":
                   "Calle de los Almendros, 6, 1.º A", "Calle Cervantes, 14, 2.º izq.",
                   "Gran Vía de Don Diego López de Haro, 41", "Avda. Manuel Siurot, s/n"; a
                   street that a recognizer reads on the same line takes the number, the
                   floor and the door that the rules read after it);
                   places from postal codes ("CEDEX" stays readable),
                   from "City, ST 90012" and British postcodes, from the postal codes of
                   other countries written before or after their town, after a street, before
                   a country or alone on their line, as in a paragraph of a letter ("8004
                   Zurich", "00-238 Warszawa", "1015 CJ Amsterdam", "Tel Aviv 6688116",
                   "Tokyo 153-0063", "Dublin D02 X285"), a place taking the department or
                   postal code written in brackets after it ("Quimper (29)", "Brest
                   (29200)"), from "né à", "domicilié à", "originaire de", from the label "à
                   :" or "a:" after a date of birth, on the next line or after a tabulation
                   on the same one ("Née le : 08.09.1956", then "à : Dakar"; "Nato il:
                   05/01/2004", then "a: Peschici"), and from the place
                   before the date of a letter ("Rennes, le 12 mars 2024"). User names come
                   from logs and chats ("user=jdupont", "[10:42] jdupont:", "opened by
                   jdupont"). A capitalized word that a conjunction or an ampersand joins to
                   a person or an organisation found with a confidence of 0.8 at least, or
                   to a person found with 0.5 at least when the span model reads the word as
                   a part of a name or an organisation however weakly (the reads that
                   attach_pii_recognizers() passes under the label "WEAK"),
                   without a value of its own, is another person beside a person ("Martin
                   and Dupont", "Dupont et Martin") and completes the name of an
                   organisation ("Clifford & Chance", "Oficina de Asilo y Refugio", "Porcu e
                   Lo Cascio S.a.s."), or is an organisation of its own after a name that
                   ends with a legal form ("Acme Ltd and Zorvane"), unless it is a function
                   word, a civility, a title or a role, a legal form, a partner word
                   ("Martin and Partners") or the head noun of an organisation, a country, a
                   region, an acronym, a greeting, a month, a day or a holiday ("Navidad"),
                   the start of a longer name, capitalized or joined by a connector
                   ("Conseil de prud'hommes"), an acronym beside an organisation or beside
                   one written as an acronym ("STD et DTCO"), a part of a compound
                   ("Nord-Ovest"), a word in capitals beside a name that is not, or a common
                   word written in capitals, opening a sentence or in a line whose words
                   take capitals, and unless the pair ends a list after a comma ("Rose,
                   Violette et Capucine", "Natale, Santo Stefano e Capodanno") or names a
                   region or a country ("Castilla y León"); German, which capitalizes its
                   nouns, joins no word after "und" this way.

                   A civility before a name is reported as title, since it tells the sex
                   of the person: "M. Dupont", "M. et Mme Martin", "Titulaire : Mme
                   VAILLANT", "MmeLamia Chaoui" when a space was lost, "Herrn" on a line of
                   its own above the name in an address block; after another
                   title, "M." is an initial ("Monsieur M. Denis"). A civility without a
                   name ("Madame, Monsieur,", "Monsieur le Procureur") stays readable.
                   Sexes and nationalities are reported as gender and nationality in
                   labelled fields, after a cue ("de nationalité française", "passeport
                   algérien", "a British citizen", "an 82 year old American", "française
                   de 73 ans", "di nazionalità messicana", "de nacionalidad mexicana",
                   "türkischer Staatsangehöriger", a German adjective with the ending of
                   its case), in apposition to a name ("Louis Patel, American,") and in
                   the cells of a row that holds a name ("PEREIRA Awa – F – belge").

                   Tables written as text are read like spreadsheets: a header line of
                   field labels ("| Nom | Sexe | Nationalité |", "Civilité;Nom;Prénom",
                   tab separated columns) types the cells of the lines below it.

                   Whatever reads them, a person, a place, an organisation or an address
                   made of generic words only stays readable: common words and their
                   plurals, function words and elisions ("Jusqu'"), technical acronyms,
                   roles, products, regulations, field labels, single letters, numbers and
                   the vocabulary of business documents ("Le Consortium", "Architecte
                   junior", "Glossaire RACI", "C I" in a column of roles, "Politique de
                   sauvegarde", "Google Chrome", "allée du SIEM"), unless the user, a label
                   or a forced type gives the value. A given name, or a civility, a title or
                   a label of names just before, keeps a person; a head noun with a word in
                   capitals after a connector ("ministère de la Pêche"), a word of its
                   own, a public body in capitals, a known name or the country, the region
                   or the town that a name opened by a capital serves ("Électricité de
                   France", "Opéra de Paris") keeps an organisation; a
                   town among the common words keeps a place; a street type before a word
                   of its own keeps an address. Pieces of codes joined by underscores
                   ("REQ_SEC_B2") or of words whose whole is generic ("Shell" in
                   "PowerShell"), page numbers of a table of contents and the identifiers
                   of the public catalogues of vulnerabilities and of the public series of
                   security advisories ("CVE-2014-0160", "CERTFR-2024-AVI-0123"), after a
                   noun of references too ("Reference: CVE-2014-0160"), name nothing
                   either. A noun of references that is a piece of the name of a machine or
                   of a file announces no reference ("FILE-SRV-12"). A program, an
                   algorithm, a protocol or a technique written with its number is no
                   person, organisation or place, whatever a recognizer reads there: a
                   product of the lexicon before the digits of its version ("Debian12"),
                   an algorithm or a suite of algorithms ("SHA256",
                   "TLS_AES_128_GCM_SHA256"), a technique of a public matrix ("T1566").

                   Technical documents name programs, versions, ports and hosts. The
                   dotted numbers of a date with a year of two digits are the version of a
                   program after a product, a word of versions, a word of comparison and
                   its preposition, a sign ("<", "@"), another version of a list or the
                   table cell of a product ("Tomcat 6.1.24", "versions publiées 6.1.25",
                   "antérieure à 6.1.25", "6.1.24, 6.2.19 et 6.3.11",
                   "| Tomcat | 7.1.24 | 7.1.26 |", "Django;4.2.17"), glued to the name of a
                   package ("requests:2.31.19"), on the line of a port scan ("22/tcp open
                   ssh OpenSSH 8.9.13"), after a name written as programs are, a capital
                   inside or a digit, when their day or month has one digit ("GitLab
                   6.3.10", "urllib3 1.26.18"), whenever they are a date in the other
                   order of day and month only ("7.25.31"), as the value of a field that
                   a word of versions or a product names ("version: 4.7.20"), after a
                   comparison and its articles or after a word of versions and a
                   preposition ("precedenti alla 10.1.33", "versions before 5.8.29"), in
                   a column that a word of versions heads ("Product;Fixed version" over
                   its rows), and wherever the document
                   writes them alone once one of them was read so; a preposition of dates
                   keeps a date ("Fassung vom 01.02.24"). The maker before its product ("Google" in "autour de
                   Google Chrome"), a port after its protocol or its server ("LDAPS 636"), a
                   code of one or two capitals and digits ("W8"), a word repeated with
                   numbers read as
                   an address ("Échelon 3 Échelon 2 Échelon 1"), a number that the acronym of a
                   code labels, read as a place, the scheme of an identifier ("pkg:"), a
                   piece of a reference in capitals and digits or of a compound in lower
                   case joined by hyphens ("kel" in "kel-billing-api") name nothing; a
                   department of two generic words at least joined by "pour", "for", "per"
                   or "para" to the organisation it serves, which a capital opens, of two
                   words at least or known by its own name, leaves that organisation alone
                   ("Direction Juridique et Technique pour Électricité de France"), while
                   "Fondation pour la Recherche", "Centre for London" and the public bodies
                   stay whole.

                3. Document-level propagation. Detection runs in two passes over a
                   document: learn() records the names established with strong evidence,
                   the places and organisations found in context, the acronym that an
                   organisation defines between parentheses after its name, its initials
                   matching ("ministère de la Pêche et des Eaux intérieures (MPEI)", the
                   name taking the words in lower case before the parenthesis), the name
                   of an organisation after its descriptor ("la société Novexa"), the name
                   fragments and the domains of e-mail addresses, webmail services left
                   out, and the versions of programs; detect() then also flags bare
                   occurrences of those names ("Dupont a signé", "le MPEI" in capitals,
                   "Novexa"), so that every mention of a person is replaced, bare
                   surnames included, reports as web addresses the host names and the web
                   sites written on those domains ("intranet.acme-conseil.fr" after
                   "j.martin@acme-conseil.fr") and leaves the versions undated. Generic
                   words are never learned.

                4. User knowledge. Regular expressions added with add_pattern() and
                   terms added with add_term() describe what is specific to an
                   organisation. The patterns take precedence over the validated scanners
                   and the rules; a term ranks with the values of its type, with the bonus
                   of the confident learned spans. Existing pseudonymization tags and
                   forced values keep precedence over them.

                5. Learned recognizers added with add_recognizer(): pii_sequence_tagger,
                   pii_span_model or any function with the same signature. Their spans
                   join the candidates above the linguistic rules and below the
                   validated scanners; a given name and a family name side by side
                   become one person, a postal code and its city one place, and a
                   confident full name feeds the propagation of channel 3. A piece they
                   read inside an organisation known by its own name or a public body of
                   the lexicon, or inside a postal code of another country with its town,
                   leaves that value whole ("Bahn" in "Deutsche Bahn", "Tokyo 153" in
                   "Tokyo 153-0063"), and so do a piece of another type read on the same
                   words ("Vueling" read as a place) and an organisation that holds a part
                   of it only ("Courrier de Le Parlement" across "Parlement européen"); a
                   span that goes beyond it keeps its own boundaries. A person that a
                   civility, a name label or the label of its column (context.label)
                   announces stays a person when they read it as an organisation, a place
                   or an address with no word of a firm or of a street ("Nom : LE
                   FLOC'H"), and when the document remembers its words as a place or an
                   organisation read elsewhere, as a whole row of a table may give a first
                   name after a number ("100003" then "Sophie", read as a postal code and
                   its town); a place that a label announces stays a place when they read
                   it as an address with no number and no type of street ("Angers" under
                   "Ville"); a first name joins the family name that follows it with a
                   capitalized particle, whatever type they give it ("Yann" and "Le
                   Floc'h"), a first name alone that they read as an organisation or a
                   place joins the family name that follows it ("Nolwenn" and "Le
                   Floc'h", unless the first name is also a common word, as "Tan" in "Tan
                   Law", or the name a word of an address, as "Milan CEDEX"), and a family
                   name written in capitals joins the first name that follows it ("LE
                   FLOC'H Anne"). A name they read, a part of which another value takes,
                   keeps its other words replaced when they may be parts of a name: the
                   given name of "cn: Ilario Venturi" where "Venturi" is a town elsewhere
                   in the document, the name of "Maelle Kerbrat Novexa" where "Novexa" is
                   an organisation; a common word left alone names nobody.

                Secrets. The values that open an access (pii_type::secret: passwords,
                passphrases, PIN and security codes, keys of programming interfaces,
                access tokens, private keys) are no personal data, and are found by the
                same channels, each for what it reads best:
                  - their form (find_secret_formats()): the lines of a private key between
                    its opening and closing lines, the tokens that a prefix of their
                    issuer opens, JSON Web Tokens, the hashes of passwords, the password of
                    an address written with its credentials
                    ("postgres://app:S3cret@db:5432/crm") and the token "Bearer" presents;
                  - the key that names them (find_secret_assignments()), in the settings of
                    a program, the variables of an environment, a JSON or YAML document,
                    the query of an address, the headers of a request, the options of a
                    command and the elements of an XML document ("DB_PASSWORD=...",
                    "\"client_secret\": \"...\"", "--password ...", "<password>...");
                  - the label of their field or of their column, in French, English,
                    Italian, Spanish and German ("Mot de passe :", "Nouveau mot de passe",
                    "Password for the VPN", "Kennwort", "Code PIN", "Codice di sicurezza"),
                    and the cue that announces them in a sentence, before a verb, a
                    separator or quotes ("le mot de passe du wifi est Tournesol2024!",
                    "Ihr Passwort lautet Sommer2024!", "Code PIN 4821"); the words that tell
                    a property of the secret announce nothing ("Longueur du mot de passe",
                    "Password policy");
                  - the document: a secret established by its form, its key or its label,
                    and that has the look of one (secret_like()), is found again wherever
                    the document writes it, and the lines of a private key written as
                    paragraphs of their own are found one by one between the lines that
                    open and close the key;
                  - the recognizers, under the label SECRET, for the secrets that a text
                    writes without any of the above ("voici les accès : jdupont /
                    Tournesol2024!"): what they read grows to the limits a secret is
                    written between (secret_chunk()), leaves the quotes or brackets taken
                    with it, and is kept when it has the look of a secret or was read with
                    a confidence of 0.85 at least, unless it is plainly something else:
                    the login at a machine of a command ("ssh root@srv-01"), the body of a
                    public key, the short name of a commit, the host of a log line, the
                    reference of an object as programs print it ("Image@a1b2c3d4e5f60718",
                    "Object@1b6d3586"), the name of a file, a symbol of code, a code of
                    capitals and digits joined by underscores ("REQ_SEC_B2"), the value of
                    a key that names no secret ("host=", "checksum:", "client_id="), a
                    program, an algorithm or a technique written with its number
                    ("Debian12", "TLS_AES_128_GCM_SHA256", "T1566"; not a product that an
                    everyday word names, which passwords are built on as well), or,
                    case aside, a value that the rules type otherwise
                    in the text ("kx-77" beside the reference "KX-77"). The name of a secret
                    before its value is a label, whatever a recognizer reads there
                    ("Jeton :");
                  - the user: add_pattern(), add_term() and the imposed terms take the type
                    secret as any other.
                A placeholder is never a secret (secret_placeholder()): a masked value, a
                field left to fill, a variable, a call, the path of a file, a word that
                tells the state of the secret ("********", "<password>", "${DB_PASSWORD}",
                "getpass.getpass()", "/run/secrets/db_password", "oublié", "required"). A
                word alone is a secret after its label when nothing else follows it on
                its line ("Mot de passe : soleil"); in a sentence, the value needs the
                look of a secret, or quotes. The token of the query of a web address is
                reported alone, the rest of the address staying readable and protected
                as it would be without it ("https://api.example.org/items?api_key=..."),
                while an address that is personal data, the credentials of a web address
                included, is reported whole with what it holds.

                The detector is a recall-oriented filter. Its output is meant to be
                pseudonymized, and a residual-risk audit of the protected document is
                still advisable before release.

            THREAD SAFETY
                detect() is const and may run concurrently; learn(), begin_document()
                and the dictionary functions must not run concurrently with anything
                else.
        !*/
    public:
        explicit pii_detector(const pii_detector_options& options = pii_detector_options());
        /*!
            ensures
                - #pattern_count() == 0
                - #recognizer_count() == 0
                - #learned_name_count() == 0
        !*/

        void add_person_name(const std::string& name);
        /*!
            ensures
                - name and its words become known person names for every document
                  processed afterwards. Used for user dictionaries and for the authors
                  found in document metadata.
        !*/

        void add_term(pii_type type, const std::string& term);
        /*!
            ensures
                - Every occurrence of term is reported with the given type: its words and
                  numbers in the same order, case and accent insensitive, separated by at
                  most two characters ("EMP-4521", "Dupont Conseil"). A number is matched
                  as a whole: the term "12345" is not found in "A12345".
                - Does nothing if type is pii_type::none or term holds no word or number.
                - The term ranks with the values of its type, with the bonus of the
                  confident learned spans; the imposed terms of the options
                  (pii_imposed_term) outrank every channel.
        !*/

        void add_allowed_term(const std::string& term);
        /*!
            ensures
                - Entities whose text equals term (case and accent insensitive) are never
                  reported: the organisation's own name, a public figure quoted in the
                  document, a product name.
        !*/

        void add_pattern(const pii_pattern& pattern);
        /*!
            ensures
                - Every match of pattern.regex (the capture group pattern.group of it),
                  passing pattern.check, is reported with pattern.type, above the
                  validated scanners.
                - Matching is done line by line, in windows of 2048 bytes that overlap by
                  512 bytes, which bounds the recursion and the backtracking of std::regex
                  on long paragraphs; '^', '$' and '\b' see the text around a window. A
                  match is reported once; a match longer than 512 bytes may be cut at the
                  end of a window.
                - #pattern_count() == pattern_count() + 1
            throws
                - error if pattern.type is none, the expression is invalid, the group does
                  not exist or the check is unknown. detect() and learn() throw error
                  naming the expression if std::regex fails while matching.
        !*/

        std::size_t pattern_count() const;
        /*!
            ensures
                - Returns the number of patterns added with add_pattern().
        !*/

        void add_recognizer(
            const pii_recognizer& recognizer,
            double min_confidence = 0.5
        );
        /*!
            ensures
                - recognizer is called on every text analysed afterwards, and its spans
                  whose confidence is at least min_confidence are added to the candidates.
                  A span whose offsets fall inside a UTF-8 character covers that character,
                  and the spaces a span holds at its ends, the no-break space that ends a
                  cell for one, are left out of it.
                - The pieces of one word, one name or one login that recognizer reports side
                  by side are merged first ("E" and "sch-sur-Alzette"; "Inès", "de" and
                  "Brunet"; "v" and "wojcikski"; "u" and "l. Długa 5"), and the at sign
                  before a login joins it ("@hpetit38"). A span that names nothing is then
                  ignored: a piece of a word that no other piece completes ("Rem" in
                  "Remplacez"), a login inside a longer token, what a protection before left
                  of a value beside the tag it wrote ("_B2" glued to the tag that took
                  "REQ_SEC"), a file name
                  ("rapport_final.docx", "journal.log2"), a single character or one repeated,
                  a common word in lower case ("month"; a place too, but for the towns among
                  the common words: "copies"), for addresses, a field label or a common word alone
                  ("Rédacteur"), a number alone before a unit ("14" in "à 14 h") and a
                  number before common words in lower case, none of them a word of an
                  address ("212 doublons", while "9e étage" and "220 broadway" stay) and,
                  for persons, places and organisations, function words alone
                  ("Votre"), a greeting, a closing or a field label alone ("Bonsoir",
                  "Cordialement", "Nom"), the words that open the label of the next field,
                  which a colon closes on their line ("Née" in "Prénom : Léonie  Née le :",
                  "Geboren" in "Vorname: Jonas  Geboren am:", "DOB" in "First name: Alice
                  DOB:"), a common word in lower case ("commande"), a
                  common word, or a compound of common words, that opens its text, its
                  line, a cell or a sentence, alone or before words in lower case, unless
                  it is a first name, a known organisation or one of the towns among the
                  common words ("Recette", "Doublon possible", "Médecin-conseil",
                  while "Paris, le 3 mars" and "Approved by: North" stay), an
                  organisation opened by an article and a word in lower case ("Le logiciel
                  Excel"), a person or a place that joins capitalized words to words in
                  lower case other than particles ("Le projet", while "Jean de La Fontaine"
                  is kept), a word in lower case, other than a first name, in a text that
                  capitalizes its words, a country alone read as an organisation
                  ("Pologne"), a country or a piece of one read as a place ("Cameroun" on
                  the line after "Douala", "Sud" in "Afrique du Sud"; a country that is also
                  the name of its capital, such as "Luxembourg", stays a place), a state or
                  a province in capitals beside a town or its postal code ("NSW" in "Sydney
                  NSW 2010", which then makes two places), regions, provinces and Länder,
                  alone or joined by "and" ("Bretagne", "Puglia e Sicilia"), a country read
                  as a person, the number of a standard ("27001" in "ISO 27001", "50600" in
                  "EN 50600"), a greeting with the common words after it ("Guten Tag",
                  "Buona serata"), a common word read alone as a person inside a sentence,
                  after no civility, title, given name or field label ("Anhang",
                  "Collega", "WARN"; the common words of the five languages hold no
                  family name, and a first name or a region after a civility stays a
                  name: "Sr. Aragón"), the civility "M." before a name
                  ("avec M. Martin", while "Monsieur M. Denis" keeps its initial), a
                  participle that opens a line before "à" ("Fait à Lyon"), a common word, a
                  head noun, a legal form or a title alone read as an organisation
                  ("Convocation", "Clinic", "Maître"), an organisation opened by a
                  common word in lower case in a text that capitalizes its names ("the
                  embassy of Spain"), terms of a medical record, a measure or a table
                  heading, whatever their case ("Créatinine", "LDL-cholestérol", "Niveau",
                  "Bilan de santé", "Audiogram"), and the capitals of a unit glued to its
                  prefix ("UI" in "mUI/L").
                - The organisations recognizer reports take the boundaries of the
                  annotation of the pii datasets. Pieces of one name are joined: pieces
                  that meet or are one space apart, that a comma, a bracket or a hyphen
                  separates before a head noun, a legal form, a trade or a partner word,
                  that an ampersand or a conjunction separates next to one, or that such
                  words alone separate ("Zenane", "Oil and", "Gas Nigeria Limited"); head
                  nouns and the place or the person they name ("Câmara Municipal de
                  Porto"); a person and the partners that follow a conjunction ("BARAN I
                  WSPÓLNICY S.A."). A person or a place read with a legal form, a partner
                  word or the head noun of a town is an organisation ("Lumelle Bt.",
                  "Stadt Karlsruhe"), and a place in brackets or after a comma that
                  follows a legal form or a head noun is a place ("Larkspur ltée, São
                  Paulo"). The name takes a capitalized head noun, trade or particle just
                  before it ("Entreprise Meyer", "City of Sydney Council", "Le Corre
                  Holdings Inc."), the legal forms, partner words, trades and head nouns
                  just after it ("Armium a.s.", "Kerexa SARL AU", "Foxglove A/S", "Weber
                  Bâtiment", "Oslo kommune"), and, when made of head nouns or legal forms
                  alone, the capitalized words around it ("TALIS CLINIC", "Club Deportivo
                  Madrid", "TOV Briora", "Instituto Désiré Carrasco"). A legal form ends
                  the name ("Solix FZE" in "Solix FZE Save"); in a line of capitals the
                  name starts after the last word of the sentence ("ELEXA LTÉE" in
                  "DIRIGE DEPUIS DIX ANS ELEXA LTÉE"); greetings, articles before a common
                  word or an acronym ("La Police nationale", "La CPAM"), an elided article
                  in lower case ("l'Auto-école du Steir"), function words that open or
                  close the name, and common words in lower case or in a line of capitals
                  are left out. A legal form keeps its own period
                  ("S.A.", "Pte. Ltd.") and leaves out the period of the sentence
                  ("Goelia SNC."). Two organisations, or two persons, that the rules read
                  on both sides of a conjunction, an ampersand or a comma stay two values
                  when a recognizer reads them as one ("Siemens Energy and Veolia Water",
                  "Enel Green Power e Veolia Water"); a name that the rules read whole,
                  its conjunction included, stays whole ("Martin et Fils"), and so does a
                  name closed by partners after the conjunction ("Gestoría Navarro y
                  Asociados S.L.") or by a legal form that ends the second name alone
                  ("Hermanos Martinez y Merino SL").
                - The calls are serialized and their results cached, keyed by the
                  SHA-256 digest of the text, until the next begin_document(): learn() and
                  detect() see the same texts and models are seldom reentrant, so
                  recognizer need not be thread safe.
                - #recognizer_count() == recognizer_count() + 1
        !*/

        std::size_t recognizer_count() const;
        /*!
            ensures
                - Returns the number of recognizers added with add_recognizer().
        !*/

        void begin_document();
        /*!
            ensures
                - Forgets what learn() recorded and the cached results of the
                  recognizers; dictionaries, patterns and recognizers are kept.
                - #learned_name_count() == 0
        !*/

        void learn(const std::string& text, const detection_context& context = detection_context());
        /*!
            ensures
                - First pass: records the names established with strong evidence in text,
                  the places and organisations found in context, and the fragments of the
                  e-mail addresses it contains.
            throws
                - error if a pattern fails while matching.
        !*/

        void learn_value(const std::string& value, pii_type type);
        /*!
            ensures
                - Records value, without the spaces at its ends, as a value of type found with
                  strong evidence, as learn() records the values it finds, without reading it:
                  a person name, a place or an organisation that detect() then finds bare in
                  the document, the domain and the fragments of an e-mail address, or a
                  secret that has the look of one, found again as it is written. A value

                  of another type, of a type left out of the options, or holding a tag teaches
                  nothing. It serves the values whose type is known beforehand, the cells of an
                  imposed column (document_anonymizer::set_imposed_columns()).
        !*/

        std::vector<pii_entity> detect(
            const std::string& text,
            const detection_context& context = detection_context()
        ) const;
        /*!
            ensures
                - Returns the entities of text, sorted by position, non-overlapping, with
                  byte offsets into text.
                - Spans that are pseudonymization tags ("[[KEYWORD:body#CCC]]" with a known
                  keyword and a check of three Crockford characters) are never reported,
                  nor anything inside them; brackets that only look like a tag are read
                  like any text.
                - Each occurrence of an imposed term of the options is reported with its
                  type: its words and numbers in the same order, each a whole run of
                  letters and digits of the text ("Alpha" is not found in "Alphabet"),
                  separated by at most two characters of one line ("Projet Alpha",
                  "PROJET-ALPHA"), read over the whole text. Of two occurrences that
                  overlap, the earlier is reported, and the longer at one position. An
                  occurrence inside an e-mail address, a web address, a date or a number
                  found by the other channels is protected with that value, which stays
                  whole; any other value that overlaps an occurrence keeps its parts
                  outside it, with their type and their confidence.
            throws
                - error if a pattern fails while matching.
        !*/

        std::size_t imposed_term_count() const;
        /*!
            ensures
                - Returns the number of imposed terms of the options that the detector
                  reads: those with a letter or a digit, of a type it reports.
        !*/

        const pii_detector_options& get_options() const;
        /*!
            ensures
                - Returns the options the detector was built with.
        !*/

        pii_type label_type(const std::string& text) const;
        /*!
            ensures
                - If text is a field label on its own ("Nom", "Date de naissance :",
                  "E-mail", "N° allocataire", "Phone No.", "first_name"), returns the type
                  of the values it introduces, otherwise pii_type::none. Document handlers
                  use it on table cells and column headers.
                - The words of a label may be joined by underscores, written in camel case
                  ("firstName", "DateOfBirth", "ZIPCode": a capital letter opens a word
                  after a lower case letter, and before one when capitals precede it) or,
                  for the commonest names of database columns, in one word ("firstname",
                  "lastname", "zipcode"). A single lower case letter opens no word of its
                  own: "eMail" reads "email".
        !*/

        std::size_t learned_name_count() const;
        /*!
            ensures
                - Returns the number of full names learn() recorded since the last
                  begin_document().
        !*/
    };

// ----------------------------------------------------------------------------------------

}

#endif // DLIB_PII_DETECTOR_ABSTRACT_H_

