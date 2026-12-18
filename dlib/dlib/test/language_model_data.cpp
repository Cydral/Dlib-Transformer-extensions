// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.

#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>
#include <dlib/data_io/distillation_traces.h>
#include <dlib/data_io/language_model_data.h>
#include <dlib/rand.h>
#include "tester.h"

namespace
{
    using namespace test;
    using namespace dlib;
    using namespace std;

    logger dlog("test.language_model_data");

    void test_language_identification()
    {
        const char* const samples[][2] = {
            {"bg", "\xD0\xA2\xD0\xBE\xD0\xB2\xD0\xB0 \xD0\xB5 \xD0\xBA\xD1\x80\xD0\xB0\xD1\x82\xD1\x8A\xD0"
                   "\xBA \xD1\x82\xD0\xB5\xD0\xBA\xD1\x81\xD1\x82 \xD0\xBD\xD0\xB0 \xD0\xB1\xD1\x8A\xD0\xBB"
                   "\xD0\xB3\xD0\xB0\xD1\x80\xD1\x81\xD0\xBA\xD0\xB8 \xD0\xB5\xD0\xB7\xD0\xB8\xD0\xBA. \xD0"
                   "\xA2\xD0\xBE\xD0\xB9 \xD0\xB5 \xD0\xBD\xD0\xB0\xD0\xBF\xD0\xB8\xD1\x81\xD0\xB0\xD0\xBD"
                   " \xD0\xB7\xD0\xB0 \xD0\xB4\xD0\xB0 \xD0\xBF\xD1\x80\xD0\xBE\xD0\xB2\xD0\xB5\xD1\x80\xD0"
                   "\xB8 \xD0\xB4\xD0\xB0\xD0\xBB\xD0\xB8 \xD0\xBF\xD1\x80\xD0\xBE\xD0\xB3\xD1\x80\xD0\xB0"
                   "\xD0\xBC\xD0\xB0\xD1\x82\xD0\xB0 \xD0\xBC\xD0\xBE\xD0\xB6\xD0\xB5 \xD0\xB4\xD0\xB0 \xD1"
                   "\x80\xD0\xB0\xD0\xB7\xD0\xBF\xD0\xBE\xD0\xB7\xD0\xBD\xD0\xB0\xD0\xB5 \xD0\xB5\xD0\xB7"
                   "\xD0\xB8\xD0\xBA\xD0\xB0, \xD0\xBA\xD0\xBE\xD0\xB9\xD1\x82\xD0\xBE \xD1\x81\xD0\xB5 "
                   "\xD0\xB8\xD0\xB7\xD0\xBF\xD0\xBE\xD0\xBB\xD0\xB7\xD0\xB2\xD0\xB0 \xD0\xB2 \xD0\xB4\xD0"
                   "\xBE\xD0\xBA\xD1\x83\xD0\xBC\xD0\xB5\xD0\xBD\xD1\x82\xD0\xB0, \xD0\xB8 \xD0\xB4\xD0\xB0"
                   " \xD0\xB3\xD0\xBE \xD0\xBE\xD1\x82\xD0\xB4\xD0\xB5\xD0\xBB\xD0\xB8 \xD0\xBE\xD1\x82 "
                   "\xD0\xB4\xD1\x80\xD1\x83\xD0\xB3\xD0\xB8\xD1\x82\xD0\xB5 \xD0\xB5\xD0\xB7\xD0\xB8\xD1"
                   "\x86\xD0\xB8."},
            {"cs", "Toto je kr\xC3\xA1tk\xC3\xBD text v \xC4\x8D"
                   "esk\xC3\xA9m jazyce. Byl naps\xC3\xA1n proto, aby se ov\xC4\x9B\xC5\x99ilo, \xC5\xBE"
                   "e program pozn\xC3\xA1 jazyk, kter\xC3\xBD je pou\xC5\xBEit v dokumentu, a \xC5\xBE"
                   "e ho odli\xC5\xA1\xC3\xAD od jin\xC3\xBD"
                   "ch jazyk\xC5\xAF, kter\xC3\xA9 jsou mu podobn\xC3\xA9."},
            {"da", "Dette er en kort tekst p\xC3\xA5 dansk. Den er skrevet for at kontrollere, om progra"
                   "mmet kan genkende det sprog, som der bruges i dokumentet, og om det kan skelne det f"
                   "ra de andre sprog."},
            {"de", "Dies ist ein kurzer Text in deutscher Sprache. Er wurde geschrieben, um zu pr\xC3\xBC"
                   "fen, ob das Programm die Sprache erkennen kann, die in dem Dokument verwendet wird, "
                   "und ob es sie von den anderen Sprachen unterscheidet."},
            {"el", "\xCE\x91\xCF\x85\xCF\x84\xCF\x8C \xCE\xB5\xCE\xAF\xCE\xBD\xCE\xB1\xCE\xB9 \xCE\xAD\xCE"
                   "\xBD\xCE\xB1 \xCF\x83\xCF\x8D\xCE\xBD\xCF\x84\xCE\xBF\xCE\xBC\xCE\xBF \xCE\xBA\xCE\xB5"
                   "\xCE\xAF\xCE\xBC\xCE\xB5\xCE\xBD\xCE\xBF \xCF\x83\xCF\x84\xCE\xB7\xCE\xBD \xCE\xB5\xCE"
                   "\xBB\xCE\xBB\xCE\xB7\xCE\xBD\xCE\xB9\xCE\xBA\xCE\xAE \xCE\xB3\xCE\xBB\xCF\x8E\xCF\x83"
                   "\xCF\x83\xCE\xB1. \xCE\x93\xCF\x81\xCE\xAC\xCF\x86\xCF\x84\xCE\xB7\xCE\xBA\xCE\xB5 \xCE"
                   "\xB3\xCE\xB9\xCE\xB1 \xCE\xBD\xCE\xB1 \xCE\xB5\xCE\xBB\xCE\xAD\xCE\xB3\xCE\xBE\xCE\xB5"
                   "\xCE\xB9 \xCE\xB1\xCE\xBD \xCF\x84\xCE\xBF \xCF\x80\xCF\x81\xCF\x8C\xCE\xB3\xCF\x81\xCE"
                   "\xB1\xCE\xBC\xCE\xBC\xCE\xB1 \xCE\xBC\xCF\x80\xCE\xBF\xCF\x81\xCE\xB5\xCE\xAF \xCE\xBD"
                   "\xCE\xB1 \xCE\xB1\xCE\xBD\xCE\xB1\xCE\xB3\xCE\xBD\xCF\x89\xCF\x81\xCE\xAF\xCF\x83\xCE"
                   "\xB5\xCE\xB9 \xCF\x84\xCE\xB7 \xCE\xB3\xCE\xBB\xCF\x8E\xCF\x83\xCF\x83\xCE\xB1 \xCF\x80"
                   "\xCE\xBF\xCF\x85 \xCF\x87\xCF\x81\xCE\xB7\xCF\x83\xCE\xB9\xCE\xBC\xCE\xBF\xCF\x80\xCE"
                   "\xBF\xCE\xB9\xCE\xB5\xCE\xAF\xCF\x84\xCE\xB1\xCE\xB9 \xCF\x83\xCF\x84\xCE\xBF \xCE\xAD"
                   "\xCE\xB3\xCE\xB3\xCF\x81\xCE\xB1\xCF\x86\xCE\xBF \xCE\xBA\xCE\xB1\xCE\xB9 \xCE\xBD\xCE"
                   "\xB1 \xCF\x84\xCE\xB7 \xCE\xB4\xCE\xB9\xCE\xB1\xCE\xBA\xCF\x81\xCE\xAF\xCE\xBD\xCE\xB5"
                   "\xCE\xB9 \xCE\xB1\xCF\x80\xCF\x8C \xCF\x84\xCE\xB9\xCF\x82 \xCE\xAC\xCE\xBB\xCE\xBB\xCE"
                   "\xB5\xCF\x82 \xCE\xB3\xCE\xBB\xCF\x8E\xCF\x83\xCF\x83\xCE\xB5\xCF\x82."},
            {"en", "This is a short text in the English language. It was written to check that the progr"
                   "am can recognize the language which is used in the document, and that it can tell it"
                   " apart from the other languages."},
            {"es", "Este es un texto corto en lengua espa\xC3\xB1ola. Fue escrito para comprobar que el "
                   "programa puede reconocer la lengua que se usa en el documento y que la distingue de "
                   "las otras lenguas que son parecidas."},
            {"et", "See on l\xC3\xBChike tekst eesti keeles. See kirjutati selleks, et kontrollida, kas "
                   "programm suudab \xC3\xA4ra tunda keele, mida dokumendis kasutatakse, ning kas ta eri"
                   "stab seda teistest keeltest, mis on sarnased."},
            {"fi", "T\xC3\xA4m\xC3\xA4 on lyhyt teksti suomen kielell\xC3\xA4. Se kirjoitettiin, jotta v"
                   "oidaan tarkistaa, ett\xC3\xA4 ohjelma tunnistaa kielen, jota asiakirjassa k\xC3\xA4y"
                   "tet\xC3\xA4\xC3\xA4n, ja ett\xC3\xA4 se erottaa sen my\xC3\xB6s muista kielist\xC3\xA4"
                   ", jotka ovat samankaltaisia."},
            {"fr", "Ceci est un texte court en langue fran\xC3\xA7"
                   "aise. Il a \xC3\xA9t\xC3\xA9 \xC3\xA9"
                   "crit pour v\xC3\xA9rifier que le programme reconna\xC3\xAEt la langue qui est utilis"
                   "\xC3\xA9"
                   "e dans le document et qu'il la distingue des autres langues qui sont proches."},
            {"ga", "Is t\xC3\xA9"
                   "acs gearr \xC3\xA9 seo i nGaeilge. Scr\xC3\xADobhadh \xC3\xA9 chun a sheice\xC3\xA1i"
                   "l go n-aithn\xC3\xADonn an cl\xC3\xA1r an teanga at\xC3\xA1 in \xC3\xBAs\xC3\xA1id s"
                   "a doicim\xC3\xA9"
                   "ad agus go nd\xC3\xA9"
                   "anann s\xC3\xA9 idirdheal\xC3\xBA idir \xC3\xAD agus na teangacha eile at\xC3\xA1 co"
                   "s\xC3\xBAil l\xC3\xA9i."},
            {"hr", "Ovo je kratak tekst na hrvatskom jeziku. Napisan je kako bi se provjerilo mo\xC5\xBE"
                   "e li program prepoznati jezik koji se koristi u dokumentu i razlikuje li ga od drugi"
                   "h jezika koji su mu sli\xC4\x8Dni."},
            {"hu", "Ez egy r\xC3\xB6vid sz\xC3\xB6veg magyar nyelven. Az\xC3\xA9rt \xC3\xADrt\xC3\xA1k, "
                   "hogy ellen\xC5\x91rizz\xC3\xA9k, a program felismeri-e a nyelvet, amely a dokumentum"
                   "ban van, \xC3\xA9s meg tudja-e k\xC3\xBCl\xC3\xB6nb\xC3\xB6ztetni a t\xC3\xB6"
                   "bbi nyelvt\xC5\x91l, amely hasonl\xC3\xB3 hozz\xC3\xA1."},
            {"it", "Questo \xC3\xA8 un breve testo in lingua italiana. \xC3\x88 stato scritto per verifi"
                   "care che il programma riconosca la lingua che \xC3\xA8 usata nel documento e che la "
                   "distingua dalle altre lingue che sono simili."},
            {"lt", "Tai yra trumpas tekstas lietuvi\xC5\xB3 kalba. Jis buvo para\xC5\xA1ytas tam, kad b\xC5"
                   "\xABt\xC5\xB3 galima patikrinti, ar programa atpa\xC5\xBE\xC4\xAFsta kalb\xC4\x85, k"
                   "uri yra naudojama dokumente, ir ar ji gali j\xC4\x85 atskirti nuo kit\xC5\xB3 kalb\xC5"
                   "\xB3."},
            {"lv", "\xC5\xA0is ir \xC4\xABss teksts latvie\xC5\xA1u valod\xC4\x81. Tas tika uzrakst\xC4\xAB"
                   "ts, lai p\xC4\x81rbaud\xC4\xABtu, vai programma var atpaz\xC4\xABt valodu, kas ir iz"
                   "mantota dokument\xC4\x81, un vai t\xC4\x81 to var at\xC5\xA1\xC4\xB7irt no cit\xC4\x81"
                   "m valod\xC4\x81m, kas ir l\xC4\xAB"
                   "dz\xC4\xABgas."},
            {"mt", "Dan huwa test qasir bil-lingwa Maltija. Inkiteb biex ji\xC4\xA1i \xC4\x8B\xC4\x8B"
                   "ekkjat jekk il-programm jag\xC4\xA7rafx il-lingwa li tintu\xC5\xBC"
                   "a fid-dokument u jekk jistax jiddistingwiha mil-lingwi l-o\xC4\xA7ra li huma simili "
                   "g\xC4\xA7"
                   "aliha."},
            {"nl", "Dit is een korte tekst in de Nederlandse taal. Hij werd geschreven om te controleren"
                   " of het programma de taal kan herkennen die in het document wordt gebruikt en of het"
                   " die van de andere talen kan onderscheiden."},
            {"pl", "To jest kr\xC3\xB3tki tekst w j\xC4\x99zyku polskim. Zosta\xC5\x82 napisany po to, a"
                   "by sprawdzi\xC4\x87, czy program rozpoznaje j\xC4\x99zyk, kt\xC3\xB3ry jest u\xC5\xBC"
                   "ywany w dokumencie, oraz czy potrafi go odr\xC3\xB3\xC5\xBCni\xC4\x87 od innych j\xC4"
                   "\x99zyk\xC3\xB3w."},
            {"pt", "Este \xC3\xA9 um texto curto em l\xC3\xADngua portuguesa. Foi escrito para verificar"
                   " que o programa reconhece a l\xC3\xADngua que \xC3\xA9 usada no documento e que a di"
                   "stingue das outras l\xC3\xADnguas que s\xC3\xA3o parecidas com ela."},
            {"ro", "Acesta este un text scurt \xC3\xAEn limba rom\xC3\xA2n\xC4\x83. A fost scris pentru "
                   "a verifica dac\xC4\x83 programul recunoa\xC8\x99te limba care este folosit\xC4\x83 \xC3"
                   "\xAEn document \xC8\x99i dac\xC4\x83 o poate deosebi de celelalte limbi care sunt as"
                   "em\xC4\x83n\xC4\x83toare."},
            {"sk", "Toto je kr\xC3\xA1tky text v slovenskom jazyku. Bol nap\xC3\xADsan\xC3\xBD preto, ab"
                   "y sa overilo, \xC4\x8Di program rozpozn\xC3\xA1 jazyk, ktor\xC3\xBD je pou\xC5\xBEit"
                   "\xC3\xBD v dokumente, a \xC4\x8Di ho dok\xC3\xA1\xC5\xBE"
                   "e odl\xC3\xAD\xC5\xA1i\xC5\xA5 od in\xC3\xBD"
                   "ch jazykov, ktor\xC3\xA9 s\xC3\xBA mu podobn\xC3\xA9."},
            {"sl", "To je kratko besedilo v slovenskem jeziku. Napisano je bilo zato, da bi preverili, a"
                   "li program prepozna jezik, ki se uporablja v dokumentu, in ali ga lahko lo\xC4\x8Di "
                   "od drugih jezikov, ki so mu podobni."},
            {"sv", "Det h\xC3\xA4r \xC3\xA4r en kort text p\xC3\xA5 svenska. Den skrevs f\xC3\xB6r att k"
                   "ontrollera att programmet kan k\xC3\xA4nna igen det spr\xC3\xA5k som anv\xC3\xA4nds "
                   "i dokumentet och att det kan skilja det fr\xC3\xA5n de andra spr\xC3\xA5ken som \xC3"
                   "\xA4r lika."},
        };
        int recognized = 0;
        for (const auto& s : samples)
        {
            double confidence = 0;
            const string found = identify_language(s[1], &confidence);
            if (found == s[0] && confidence >= 0.6) ++recognized;
            else dlog << LINFO << "language " << s[0] << " read as \"" << found << "\" (" << confidence << ")";
        }
        DLIB_TEST_MSG(recognized == 24, recognized);

        // A text too short, numbers, mixed scripts and Russian give no language.
        double confidence = 1;
        DLIB_TEST(identify_language("Bonjour", &confidence).empty() && confidence == 0);
        DLIB_TEST(identify_language("12 345 678 90 12.5 3,14 2026-11-27 4 096 65 536 1 048 576").empty());
        DLIB_TEST(identify_language("\xD0\xAD\xD1\x82\xD0\xBE \xD0\xBA\xD0\xBE\xD1\x80\xD0\xBE\xD1\x82\xD0\xBA"
                                    "\xD0\xB8\xD0\xB9 \xD1\x82\xD0\xB5\xD0\xBA\xD1\x81\xD1\x82 \xD0\xBD\xD0\xB0 "
                                    "\xD1\x80\xD1\x83\xD1\x81\xD1\x81\xD0\xBA\xD0\xBE\xD0\xBC \xD1\x8F\xD0\xB7\xD1"
                                    "\x8B\xD0\xBA\xD0\xB5, \xD0\xB8 \xD0\xBE\xD0\xBD \xD0\xBD\xD0\xB5 \xD0\xB1\xD0"
                                    "\xBE\xD0\xBB\xD0\xB3\xD0\xB0\xD1\x80\xD1\x81\xD0\xBA\xD0\xB8\xD0\xB9.").empty());

        // A long English text with French quotes stays English; its first 256 KiB decide.
        string mixed;
        while (mixed.size() < (300u << 10))
            mixed += "The committee reviewed the report and it was agreed that the results of the study "
                     "are reliable. ";
        mixed += "Le comit\xC3\xA9 a valid\xC3\xA9 le rapport et les r\xC3\xA9sultats de l'\xC3\xA9tude. ";
        DLIB_TEST(identify_language(mixed) == "en");
    }

    void test_text_quality()
    {
        const text_quality prose = measure_text_quality(
            "The committee reviewed the report.\nIt was agreed that the results are reliable.\n");
        DLIB_TEST(prose.lines == 2);
        DLIB_TEST(prose.words == 13);
        DLIB_TEST(prose.letter_share > 0.9);
        DLIB_TEST(prose.repeated_line_share == 0);
        DLIB_TEST(prose.repeated_ngram_share == 0);
        DLIB_TEST(prose.characters == 80);

        const text_quality table = measure_text_quality("12.5\t13.7\t14.2\n15.0\t16.1\t17.9\nTotal\t84.4\n");
        DLIB_TEST(table.letter_share < 0.2);

        // Boilerplate: the same footer on every page.
        string pages;
        for (int i = 0; i < 4; ++i)
            pages += "Page body number " + string(1, char('A' + i)) + " with its own words.\n"
                     "Confidential - do not distribute\n";
        const text_quality boiler = measure_text_quality(pages);
        DLIB_TEST(boiler.lines == 8);
        DLIB_TEST(boiler.repeated_line_share > 0.3 && boiler.repeated_line_share < 0.6);

        // Blanks collapse before lines compare.
        const text_quality spaced = measure_text_quality("same   line\n  same line \n");
        DLIB_TEST(spaced.repeated_line_share == 0.5);

        // A sentence repeated many times on one line repeats its sequences of five words.
        string loop;
        for (int i = 0; i < 20; ++i) loop += "buy cheap watches online today ";
        const text_quality spam = measure_text_quality(loop);
        DLIB_TEST(spam.repeated_ngram_share > 0.9);
        DLIB_TEST(spam.repeated_line_share == 0);

        // Letters of every script count; invalid bytes are characters without letters.
        const text_quality greek = measure_text_quality("\xCE\xB1\xCE\xB2\xCE\xB3 \xD0\xB4\xD0\xB5 \xFF");
        DLIB_TEST(greek.letters == 5 && greek.characters == 8 && greek.words == 2);
    }

    void test_corpus_format()
    {
        const std::vector<string> texts = {
            "First line\r\nsecond line\r\n",
            "A document quoting the sentinel\n<<<doc>>>\nand going on",
            "<<<assistant>>>",
            "  \n\n",
            "Last one\n\n\n"};
        ostringstream out;
        for (const auto& t : texts) write_corpus_document(out, t);
        const string written = out.str();
        DLIB_TEST(written.find("\r") == string::npos);
        DLIB_TEST(written.find("\n<<<doc>>> \n") != string::npos);

        istringstream in(written);
        std::vector<string> documents;
        read_document_corpus(in, documents);
        DLIB_TEST_MSG(documents.size() == 4, documents.size());
        DLIB_TEST(documents[0] == "First line\nsecond line");
        DLIB_TEST(documents[1] == "A document quoting the sentinel\n<<<doc>>> \nand going on");
        DLIB_TEST(documents[2] == "<<<assistant>>>");
        DLIB_TEST(documents[3] == "Last one");

        const string path = "language_model_data_corpus.txt";
        {
            ofstream file(path, ios::binary);
            file << "header comment\n" << written;
        }
        std::vector<string> loaded;
        load_document_corpus(path, loaded);
        std::remove(path.c_str());
        DLIB_TEST(loaded == documents);
    }

    void test_near_duplicates()
    {
        // A text of 400 distinct words, one with a word in fifty changed, and one of other words.
        string base, edited, other;
        for (int i = 0; i < 400; ++i)
        {
            const string w = "w" + std::to_string(i * 7919 % 100003);
            base += w + " ";
            edited += (i % 50 == 25 ? string("changed") + std::to_string(i) : w) + " ";
            other += "x" + std::to_string(i * 104729 % 100019) + " ";
        }
        const std::vector<uint16_t> a = text_minhash(base);
        const std::vector<uint16_t> b = text_minhash(edited);
        const std::vector<uint16_t> c = text_minhash(other);
        DLIB_TEST(a.size() == minhash_size && b.size() == minhash_size);
        // Eight words changed alter 8 * 5 sequences of 396: a Jaccard similarity of 356 / 436, about 0.82.
        const double similar = minhash_similarity(a, b);
        DLIB_TEST_MSG(similar > 0.6 && similar < 0.98, similar);
        DLIB_TEST(minhash_similarity(a, c) < 0.1);
        DLIB_TEST(minhash_similarity(a, a) == 1);
        // Case, punctuation and the blanks between words leave the signature as it was.
        string shouted = base;
        for (char& ch : shouted)
            if (ch >= 'a' && ch <= 'z') ch = static_cast<char>(ch - 32);
        for (size_t k = 0; k < shouted.size(); ++k)
            if (shouted[k] == ' ' && k % 3 == 0) shouted[k] = ',';
        DLIB_TEST(text_minhash(shouted) == a);
        DLIB_TEST(text_minhash("") == std::vector<uint16_t>(minhash_size, 0xFFFF));
        DLIB_TEST(text_minhash("two words") != text_minhash("other words"));
        // A fixed function: the values of a known text, from one release to the next.
        const std::vector<uint16_t> known = text_minhash("the quick brown fox jumps over the lazy dog");
        uint64_t folded = 0;
        for (uint16_t v : known) folded = folded * 31 + v;
        DLIB_TEST_MSG(folded == 217051922046558941ull, folded);
        // And of a text of other scripts and accents, which the tables of unicode_text read.
        const std::vector<uint16_t> other_scripts = text_minhash("\xC3\x89t\xC3\xA9 \xC3\xA0 Z\xC3\xBCrich, "
            "\xCE\xBA\xCE\xB1\xCE\xBB\xCE\xB7\xCE\xBC\xCE\xAD\xCF\x81\xCE\xB1 \xD0\xBC\xD0\xB8\xD1\x80 "
            "\xE6\x97\xA5\xE6\x9C\xAC 2026");
        uint64_t folded_scripts = 0;
        for (uint16_t v : other_scripts) folded_scripts = folded_scripts * 31 + v;
        DLIB_TEST_MSG(folded_scripts == 8400435705705264127ull, folded_scripts);
        DLIB_TEST(text_minhash("\xC3\xA9t\xC3\xA9 \xC3\x80 Z\xC3\x9CRICH, \xCE\x9A\xCE\x91\xCE\x9B\xCE\x97\xCE\x9C"
            "\xCE\x88\xCE\xA1\xCE\x91 \xD0\x9C\xD0\x98\xD0\xA0 \xE6\x97\xA5\xE6\x9C\xAC 2026") == other_scripts);

        // The index finds a near duplicate, the one that agrees most, and forgets a document removed.
        near_duplicate_index index(0.8);
        index.add(1, c);
        unsigned long id = 0;
        double similarity = 0;
        DLIB_TEST(!index.find(a, id));
        index.add(2, a);
        DLIB_TEST(index.find(a, id, &similarity) && id == 2 && similarity == 1);
        DLIB_TEST(index.size() == 2 && index.contains(2));
        DLIB_TEST(index.remove(2) && !index.remove(2) && !index.find(a, id) && index.size() == 1);
        // Many documents: each finds itself and no other, through the growth of the table and the compaction.
        dlib::rand rnd(3);
        std::vector<std::vector<uint16_t>> many;
        for (unsigned long k = 0; k < 3000; ++k)
        {
            string t;
            for (int w = 0; w < 60; ++w) t += "v" + std::to_string(rnd.get_random_32bit_number() % 1000000) + " ";
            many.push_back(text_minhash(t));
            index.add(100 + k, many.back());
        }
        // Half of them and one more removed: the removed slots outnumber the others, which compacts them.
        for (unsigned long k = 0; k < 3000; k += 2)
            index.remove(100 + k);
        index.remove(101);
        bool alone = true;
        for (unsigned long k = 0; k < 3000; ++k)
        {
            const bool found = index.find(many[k], id);
            alone = alone && (k % 2 == 0 || k == 1 ? !found : found && id == 100 + k);
        }
        DLIB_TEST(alone && index.size() == 1500);
        // A document added again after the compaction, and in place of its former signature.
        index.add(101, many[1]);
        index.add(103, many[1]);
        DLIB_TEST(index.find(many[1], id) && id == 101 && !index.find(many[3], id) && index.size() == 1501);
        // At a threshold of 0.75, a document that disagrees once in each band is found all the same.
        near_duplicate_index loose(0.75);
        std::vector<uint16_t> shifted = many[5];
        for (size_t band = 0; band < 16; ++band)
            shifted[band * 4] = static_cast<uint16_t>(shifted[band * 4] + 1);
        loose.add(5, many[5]);
        DLIB_TEST(loose.find(shifted, id, &similarity) && id == 5 && similarity == 0.75);
        // An index moved from is empty, of the same threshold, finds nothing and takes documents again.
        near_duplicate_index taken = std::move(loose);
        DLIB_TEST(taken.find(many[5], id) && id == 5);
        DLIB_TEST(!loose.find(many[5], id) && loose.size() == 0 && loose.threshold() == 0.75);
        loose.add(6, many[6]);
        DLIB_TEST(loose.find(many[6], id) && id == 6 && loose.size() == 1);
        near_duplicate_index assigned(0.9);
        assigned.add(8, many[8]);
        assigned = std::move(taken);
        DLIB_TEST(assigned.find(many[5], id) && id == 5 && assigned.threshold() == 0.75 && !assigned.contains(8));
        DLIB_TEST(taken.size() == 0 && !taken.find(many[5], id));
        // A document replaced many times over, the slots of its former signatures compacted by add() as they
        // outnumber the others: the last signature found, the former ones not, the other document kept.
        near_duplicate_index replaced(0.8);
        replaced.add(1, many[0]);
        for (unsigned long k = 1; k < 2600; ++k)
            replaced.add(2, many[k]);
        DLIB_TEST(replaced.size() == 2 && replaced.find(many[2599], id) && id == 2);
        DLIB_TEST(!replaced.find(many[2598], id) && replaced.find(many[0], id) && id == 1);
        // A copy takes the threshold and the documents, and stays apart from its source: a signature that agrees on
        // 56 of the 64 values of a document is found at 0.8, which 0.9 would not take.
        near_duplicate_index copied(0.9);
        copied = replaced;
        replaced.remove(1);
        std::vector<uint16_t> close = many[0];
        for (size_t band = 0; band < 8; ++band)
            close[band * 8 + 1] = static_cast<uint16_t>(close[band * 8 + 1] + 1);
        DLIB_TEST(copied.threshold() == 0.8 && copied.size() == 2 && copied.find(close, id, &similarity) && id == 1 &&
            similarity == 0.875);
        DLIB_TEST(replaced.size() == 1 && !replaced.find(many[0], id));
        index.clear();
        DLIB_TEST(index.size() == 0 && !index.find(c, id) && index.threshold() == 0.8);
        bool refused = false;
        try { index.add(7, std::vector<uint16_t>(3, 0)); }
        catch (const std::invalid_argument&) { refused = true; }
        DLIB_TEST(refused);
    }

    // The ends of a tokenization given by its pieces.
    std::vector<long> ends_of (const std::vector<std::string>& pieces)
    {
        std::vector<long> ends;
        long at = 0;
        for (const std::string& p : pieces)
        {
            at += static_cast<long>(p.size());
            ends.push_back(at);
        }
        return ends;
    }

    bool same_chunk (const token_chunk& c, long tb, long te, long sb, long se)
    {
        return c.teacher_begin == tb && c.teacher_end == te && c.student_begin == sb && c.student_end == se;
    }

    void test_alignment ()
    {
        print_spinner();
        // Every boundary shared: one chunk per boundary.
        {
            const std::string text = "Hello, world";
            const std::vector<long> t = ends_of({"Hello", ",", " world"});
            const std::vector<long> s = ends_of({"Hel", "lo", ",", " wor", "ld"});
            const std::vector<token_chunk> c = align_token_chunks(text, t, s, false);
            DLIB_TEST(c.size() == 3);
            DLIB_TEST(same_chunk(c[0], 0, 1, 0, 2));
            DLIB_TEST(same_chunk(c[1], 1, 2, 2, 3));
            DLIB_TEST(same_chunk(c[2], 2, 3, 3, 5));
            // Each of these offsets ends a word as well.
            const std::vector<token_chunk> w = align_token_chunks(text, t, s, true);
            DLIB_TEST(w.size() == 3);
            DLIB_TEST(same_chunk(w[2], 2, 3, 3, 5));
        }
        // A boundary inside a word joins the chunk after it when chunks end at words.
        {
            const std::string text = "unbelievable";
            const std::vector<long> t = ends_of({"un", "believ", "able"});
            const std::vector<long> s = ends_of({"un", "believable"});
            const std::vector<token_chunk> parts = align_token_chunks(text, t, s, false);
            DLIB_TEST(parts.size() == 2);
            DLIB_TEST(same_chunk(parts[0], 0, 1, 0, 1));
            DLIB_TEST(same_chunk(parts[1], 1, 3, 1, 2));
            const std::vector<token_chunk> words = align_token_chunks(text, t, s);
            DLIB_TEST(words.size() == 1);
            DLIB_TEST(same_chunk(words[0], 0, 3, 0, 2));
        }
        // Tokenizations that agree at the end of each word alone give one chunk a word, word rule or not.
        {
            const std::string text = "running fast";
            const std::vector<token_chunk> c = align_token_chunks(text, ends_of({"run", "ning", " fast"}),
                ends_of({"runn", "ing", " fa", "st"}), false);
            DLIB_TEST(c.size() == 2);
            DLIB_TEST(same_chunk(c[0], 0, 2, 0, 2));
            DLIB_TEST(same_chunk(c[1], 2, 3, 2, 4));
        }
        // A token of zero bytes keeps its chunk out; the chunks after it stay.
        {
            const std::string text = "a b";
            std::vector<long> t = {0, 1, 3};                    // an opening mark of no bytes, then "a", " b"
            const std::vector<long> s = ends_of({"a", " b"});
            std::vector<token_chunk> c = align_token_chunks(text, t, s);
            DLIB_TEST(c.size() == 1);
            DLIB_TEST(same_chunk(c[0], 2, 3, 1, 2));
            t = {1, 1, 3};                                      // a mark of no bytes after "a"
            c = align_token_chunks(text, t, s);
            DLIB_TEST(c.size() == 1);
            DLIB_TEST(same_chunk(c[0], 0, 1, 0, 1));
        }
        // The text beyond the shorter tokenization belongs to no chunk.
        {
            const std::string text = "one two three";
            const std::vector<token_chunk> c = align_token_chunks(text, ends_of({"one", " two"}),
                ends_of({"one", " two", " three"}));
            DLIB_TEST(c.size() == 2);
            DLIB_TEST(same_chunk(c[1], 1, 2, 1, 2));
            DLIB_TEST(align_token_chunks(text, {}, ends_of({"one"})).empty());
        }
        // A text cut from a longer one: its end ends a word when the byte after it is a boundary, or none follows.
        {
            const std::string piece = "the runn";
            const std::vector<long> t = ends_of({"the", " run", "n"}), s = ends_of({"the", " runn"});
            DLIB_TEST(align_token_chunks(piece, t, s, true, 'i').size() == 1);
            DLIB_TEST(align_token_chunks(piece, t, s, true, ' ').size() == 2);
            DLIB_TEST(align_token_chunks(piece, t, s, true).size() == 2);
            DLIB_TEST(align_token_chunks(piece, t, s, false, 'i').size() == 2);
            DLIB_TEST(align_token_chunks("the runs.", ends_of({"the", " runs", "."}), ends_of({"the", " run", "s."}),
                true, 'x').size() == 2);
        }
        // Offsets that go back, or past the text, are refused.
        {
            bool refused = false;
            try { align_token_chunks("abc", {2, 1}, {3}); }
            catch (const error&) { refused = true; }
            DLIB_TEST(refused);
            refused = false;
            try { align_token_chunks("abc", {3}, {-1, 3}); }
            catch (const error&) { refused = true; }
            DLIB_TEST(refused);
            refused = false;
            try { align_token_chunks("abc", {4}, {3}); }
            catch (const error&) { refused = true; }
            DLIB_TEST(refused);
        }
    }

    // The batch of the gradient checks: two windows of six positions over a vocabulary of seven tokens.
    const long ctd_samples = 2, ctd_positions = 6, ctd_vocab = 7;

    std::vector<cross_tokenizer_target> batch_targets ()
    {
        std::vector<cross_tokenizer_target> targets(ctd_samples);
        dlib::rand rnd(3);
        for (long i = 0; i < ctd_samples; ++i)
        {
            targets[static_cast<size_t>(i)].hard.set_size(ctd_positions);
            for (long p = 0; p < ctd_positions; ++p)
                targets[static_cast<size_t>(i)].hard(p) = rnd.get_integer_in_range(0, ctd_vocab);
        }
        // Chunks of one, two and three positions, one of them under the teacher, one over it.
        targets[0].chunks = {{0, 2, -1.5f}, {2, 3, -0.2f}, {4, 6, -6.0f}};
        targets[1].chunks = {{1, 4, -2.5f}, {5, 6, -0.05f}};
        return targets;
    }

    resizable_tensor random_logits ()
    {
        resizable_tensor z(ctd_samples, 1, ctd_positions, ctd_vocab);
        tt::tensor_rand rnd(7);
        rnd.fill_gaussian(z, 0, 1.5);
        return z;
    }

    // The value of the chunk term for logits z.
    double chunk_value (const tensor& z, const std::vector<cross_tokenizer_target>& targets, double temperature)
    {
        resizable_tensor g;
        g.copy_size(z);
        g = 0;
        return add_chunk_likelihood_gradient(z, targets.begin(), temperature, 1.0, 1e9, -1, g);
    }

    void test_chunk_gradient ()
    {
        print_spinner();
        const std::vector<cross_tokenizer_target> targets = batch_targets();
        for (double temperature : {1.0, 100.0})
        {
            resizable_tensor z = random_logits();
            resizable_tensor g;
            g.copy_size(z);
            g = 0;
            long scored = -1;
            const double value = add_chunk_likelihood_gradient(z, targets.begin(), temperature, 1.0, 1e9, -1, g,
                &scored);
            DLIB_TEST(scored == 5);
            DLIB_TEST(std::isfinite(value) && value > 0);
            // The gradient against central differences of the value.
            double worst = 0;
            const float h = 1e-2f;
            for (size_t k = 0; k < z.size(); ++k)
            {
                const float keep = z.host()[k];
                z.host()[k] = keep + h;
                const double up = chunk_value(z, targets, temperature);
                z.host()[k] = keep - h;
                const double down = chunk_value(z, targets, temperature);
                z.host()[k] = keep;
                const double numeric = (up - down) / (2 * h);
                worst = std::max(worst, std::abs(numeric - g.host()[k]) / (1e-3 + std::abs(numeric)));
            }
            dlog << LINFO << "chunk gradient, temperature " << temperature << ": worst relative error " << worst;
            DLIB_TEST_MSG(worst < 2e-2, "temperature " << temperature << ", worst relative error " << worst);

            // The weight scales the gradient alone, and adds to what the gradient held.
            resizable_tensor twice;
            twice.copy_size(z);
            twice = 1;
            const double same = add_chunk_likelihood_gradient(z, targets.begin(), temperature, 2.0, 1e9, -1, twice);
            DLIB_TEST(std::abs(same - value) < 1e-9 * std::max(1.0, value));
            double off = 0;
            for (size_t k = 0; k < z.size(); ++k)
                off = std::max(off, static_cast<double>(std::abs(twice.host()[k] - 1 - 2 * g.host()[k])));
            DLIB_TEST(off < 1e-5);
        }
    }

    void test_chunk_rules ()
    {
        print_spinner();
        resizable_tensor z = random_logits();
        resizable_tensor g;
        g.copy_size(z);
        // A chunk over an ignored target, and one the teacher could not score, stay out.
        std::vector<cross_tokenizer_target> targets = batch_targets();
        targets[0].hard(4) = 99;
        targets[1].chunks[1].teacher_log_prob = std::numeric_limits<float>::quiet_NaN();
        g = 0;
        long scored = -1;
        add_chunk_likelihood_gradient(z, targets.begin(), 100.0, 1.0, 8.0, 99, g, &scored);
        DLIB_TEST(scored == 3);
        for (long c = 0; c < ctd_vocab; ++c)
        {
            DLIB_TEST(g.host()[tensor_index(g, 0, 0, 4, c)] == 0);
            DLIB_TEST(g.host()[tensor_index(g, 1, 0, 5, c)] == 0);
        }
        // No chunk: no term and no gradient.
        std::vector<cross_tokenizer_target> none = batch_targets();
        for (cross_tokenizer_target& t : none)
            t.chunks.clear();
        g = 0;
        DLIB_TEST(add_chunk_likelihood_gradient(z, none.begin(), 100.0, 1.0, 8.0, -1, g, &scored) == 0);
        DLIB_TEST(scored == 0 && dlib::max(dlib::abs(mat(g))) == 0);

        /*
            A student far more certain of a chunk than the teacher: the weight of the chunk, (b - a) / (1 - b), would
            be about 73; bounded to 8, it bounds the gradient at the target logit to 8 (1 - P).
        */
        resizable_tensor sure(1, 1, 2, 3);
        sure = 0;
        sure.host()[tensor_index(sure, 0, 0, 0, 1)] = 5;
        std::vector<cross_tokenizer_target> one(1);
        one[0].hard.set_size(2);
        one[0].hard = 1;
        one[0].chunks = {{0, 1, -1.0f}};
        resizable_tensor gs;
        gs.copy_size(sure);
        gs = 0;
        add_chunk_likelihood_gradient(sure, one.begin(), 100.0, 1.0, 8.0, -1, gs);
        const double p = 1 / (1 + 2 * std::exp(-5.0));
        const double a = std::exp(-1.0 / 100), b = std::pow(p, 1.0 / 100);
        const double d = (b - a) / (1 - b);
        DLIB_TEST(d > 70 && d < 80);
        const float at_target = gs.host()[tensor_index(gs, 0, 0, 0, 1)];
        DLIB_TEST_MSG(std::abs(at_target - 8 * (1 - p)) < 1e-5, at_target << " for " << 8 * (1 - p));
        // The whole row of the chunk is bounded alike, and the position out of the chunk keeps no gradient.
        for (long c : {0L, 2L})
            DLIB_TEST(std::abs(gs.host()[tensor_index(gs, 0, 0, 0, c)] + 8 * (1 - p) / 2) < 1e-5);
        for (long c = 0; c < 3; ++c)
            DLIB_TEST(gs.host()[tensor_index(gs, 0, 0, 1, c)] == 0);
        // Unbounded, the same chunk weighs its whole derivative.
        gs = 0;
        add_chunk_likelihood_gradient(sure, one.begin(), 100.0, 1.0, 1e12, -1, gs);
        const float unbounded = gs.host()[tensor_index(gs, 0, 0, 0, 1)];
        DLIB_TEST_MSG(std::abs(unbounded - d * (1 - p)) < 1e-3 * d * (1 - p), unbounded << " for " << d * (1 - p));

        /*
            Chunks that overlap each add their term: the term of a batch whose chunks [0, 4) and [1, 3) share
            two positions is the mean of the terms of each chunk alone, and so is its gradient, the same at
            every call.
        */
        std::vector<cross_tokenizer_target> both = batch_targets();
        both.resize(1);
        both[0].chunks = {{0, 4, -2.0f}, {1, 3, -0.7f}};
        std::vector<cross_tokenizer_target> first = both, second = both;
        first[0].chunks.resize(1);
        second[0].chunks.erase(second[0].chunks.begin());
        resizable_tensor zo(1, 1, ctd_positions, ctd_vocab);
        tt::tensor_rand(11).fill_gaussian(zo, 0, 1.5);
        resizable_tensor g_both, g_first, g_second;
        for (resizable_tensor* t : {&g_both, &g_first, &g_second})
        {
            t->copy_size(zo);
            *t = 0;
        }
        const double v_both = add_chunk_likelihood_gradient(zo, both.begin(), 10.0, 1.0, 8.0, -1, g_both, &scored);
        DLIB_TEST(scored == 2);
        const double v_first = add_chunk_likelihood_gradient(zo, first.begin(), 10.0, 1.0, 8.0, -1, g_first);
        const double v_second = add_chunk_likelihood_gradient(zo, second.begin(), 10.0, 1.0, 8.0, -1, g_second);
        DLIB_TEST(std::abs(v_both - (v_first + v_second) / 2) < 1e-9 * std::max(1.0, v_both));
        double apart = 0;
        for (size_t k = 0; k < zo.size(); ++k)
            apart = std::max(apart, static_cast<double>(std::abs(g_both.host()[k] -
                (g_first.host()[k] + g_second.host()[k]) / 2)));
        DLIB_TEST_MSG(apart < 1e-6, apart);
        for (int again = 0; again < 20; ++again)
        {
            resizable_tensor g_again;
            g_again.copy_size(zo);
            g_again = 0;
            add_chunk_likelihood_gradient(zo, both.begin(), 10.0, 1.0, 8.0, -1, g_again);
            DLIB_TEST(dlib::max(dlib::abs(mat(g_again) - mat(g_both))) == 0);
        }
    }

    /*
        A teacher that writes down the windows it reads. The logit of the token that follows position t is
        t + 1, the tokens the window holds up to t, plus one half when the window starts with token 3, the
        opening token of the texts below; every other logit is 0, so that the score of a token tells the
        context it was read in.
    */
    struct window_teacher
    {
        static const long vocab = 1000;
        std::vector<std::vector<int>> windows;
        resizable_tensor out;

        void set_context (long, long) {}

        const tensor& forward_prefill (const std::vector<int>& ids)
        {
            windows.push_back(ids);
            const long len = static_cast<long>(ids.size());
            out.set_size(1, 1, len, vocab);
            out = 0;
            for (long t = 0; t + 1 < len; ++t)
                out.host()[tensor_index(out, 0, 0, t, ids[static_cast<size_t>(t + 1)])] =
                    static_cast<float>(t + 1 + (ids[0] == 3 ? 0.5 : 0.0));
            return out;
        }
    };

    void test_scoring_windows ()
    {
        print_spinner();
        for (bool keep : {false, true})
        {
            for (long window : {2L, 3L, 4L, 5L, 8L})
            {
                if (keep && window < 3)
                    continue;
                for (long n : {1L, 2L, 5L, 8L, 9L, 23L})
                {
                    std::vector<int> ids(static_cast<size_t>(n));
                    for (long k = 0; k < n; ++k)
                        ids[static_cast<size_t>(k)] = static_cast<int>(k + 3);
                    window_teacher teacher;
                    std::vector<float> lp;
                    score_text_tokens(teacher, ids, window, lp, keep);
                    DLIB_TEST(lp.size() == ids.size() && std::isnan(lp[0]));
                    size_t read = 0;
                    for (const std::vector<int>& w : teacher.windows)
                    {
                        DLIB_TEST(static_cast<long>(w.size()) <= window);
                        DLIB_TEST(!keep || w[0] == 3);
                        read += w.size();
                    }
                    // Each window reads half a run of new text at least.
                    const long half = std::max(1L, (window - (keep ? 1 : 0)) / 2);
                    DLIB_TEST(static_cast<long>(read) <= (n / half + 2) * window);
                    for (long k = 1; k < n; ++k)
                    {
                        // The longest context any window gave the token, and whether that window opened with token 3.
                        long best = 0;
                        bool opened = false;
                        for (const std::vector<int>& w : teacher.windows)
                            for (size_t at = 1; at < w.size(); ++at)
                                if (w[at] == ids[static_cast<size_t>(k)] && static_cast<long>(at) > best)
                                {
                                    best = static_cast<long>(at);
                                    opened = w[0] == 3;
                                }
                        const double v = lp[static_cast<size_t>(k)];
                        const double read_in = v + std::log(window_teacher::vocab - 1.0) - std::log(-std::expm1(v));
                        DLIB_TEST_MSG(best > 0 && std::abs(read_in - (best + (opened ? 0.5 : 0.0))) < 1e-3,
                            "window " << window << ", keep " << keep << ", " << n << " tokens, token " << k
                            << ": read in " << read_in << " for " << best + (opened ? 0.5 : 0.0));
                    }
                }
            }
        }
    }

    // The smallest stand-in for the subnetwork of a loss layer: its output and the gradient it receives.
    struct stand_in
    {
        resizable_tensor out, grad;
        const tensor& get_output() const { return out; }
        tensor& get_gradient_input() { return grad; }
        unsigned int sample_expansion_factor() const { return 1; }
    };

    void test_loss_layer ()
    {
        print_spinner();
        const std::vector<cross_tokenizer_target> targets = batch_targets();
        resizable_tensor input(ctd_samples, 1, ctd_positions, 1);
        input = 0;
        for (double alpha : {0.0, 0.3, 1.0})
        {
            loss_cross_tokenizer_distillation_ loss;
            loss.set_alpha(alpha);
            loss.set_temperature(10);
            loss.set_weight_bound(1e9);
            stand_in sub;
            sub.out = random_logits();
            sub.grad.copy_size(sub.out);
            const double value = loss.compute_loss_value_and_gradient(input, targets.begin(), sub);
            resizable_tensor g = sub.grad;
            double worst = 0;
            const float h = 1e-2f;
            for (size_t k = 0; k < sub.out.size(); ++k)
            {
                const float keep = sub.out.host()[k];
                sub.out.host()[k] = keep + h;
                const double up = loss.compute_loss_value_and_gradient(input, targets.begin(), sub);
                sub.out.host()[k] = keep - h;
                const double down = loss.compute_loss_value_and_gradient(input, targets.begin(), sub);
                sub.out.host()[k] = keep;
                const double numeric = (up - down) / (2 * h);
                worst = std::max(worst, std::abs(numeric - g.host()[k]) / (1e-3 + std::abs(numeric)));
            }
            DLIB_TEST(std::isfinite(value));
            DLIB_TEST_MSG(worst < 2e-2, "alpha " << alpha << ", worst relative error " << worst);
            // Without the chunk term the loss is the mean cross-entropy of the twelve positions.
            if (alpha == 0)
            {
                double ce = 0;
                for (long i = 0; i < ctd_samples; ++i)
                    for (long p = 0; p < ctd_positions; ++p)
                    {
                        double sum = 0;
                        for (long c = 0; c < ctd_vocab; ++c)
                            sum += std::exp(sub.out.host()[tensor_index(sub.out, i, 0, p, c)]);
                        ce += std::log(sum) - sub.out.host()[tensor_index(sub.out, i, 0, p,
                            static_cast<long>(targets[static_cast<size_t>(i)].hard(p)))];
                    }
                DLIB_TEST(std::abs(value - ce / (ctd_samples * ctd_positions)) < 1e-5);
            }
        }

        // The settings travel with the network.
        loss_cross_tokenizer_distillation_ a, b;
        a.set_ignore_index(5);
        a.set_temperature(30);
        a.set_alpha(0.25);
        a.set_weight_bound(3);
        std::ostringstream out;
        serialize(a, out);
        std::istringstream in(out.str());
        deserialize(b, in);
        DLIB_TEST(b.get_ignore_index() == 5 && b.get_temperature() == 30 && b.get_alpha() == 0.25 &&
            b.get_weight_bound() == 3);
        std::ostringstream tout;
        serialize(targets, tout);
        std::istringstream tin(tout.str());
        std::vector<cross_tokenizer_target> back;
        deserialize(back, tin);
        DLIB_TEST(back.size() == targets.size() && back[1].chunks.size() == 2 && back[1].chunks[0].end == 4 &&
            back[1].chunks[0].teacher_log_prob == -2.5f && back[0].hard == targets[0].hard);
    }

    /*
        A student taught by chunks alone takes the probability the teacher gives each chunk: positions that always
        hold the same two tokens, a chunk the teacher gives a quarter, end at a probability of a quarter for the two
        tokens together, where the cross-entropy would make them certain.
    */
    void test_training ()
    {
        print_spinner();
        using net_type = loss_cross_tokenizer_distillation<linear<6, embeddings<6, 8, input<matrix<int, 0, 1>>>>>;
        net_type net;
        net.loss_details().set_alpha(1);
        net.loss_details().set_temperature(100);
        std::vector<matrix<int, 0, 1>> x(4, matrix<int, 0, 1>(4));
        std::vector<cross_tokenizer_target> y(4);
        for (size_t i = 0; i < x.size(); ++i)
        {
            x[i] = 0, 1, 2, 3;
            y[i].hard.set_size(4);
            y[i].hard = 1, 2, 3, 4;
            y[i].chunks = {{0, 2, static_cast<float>(std::log(0.25))}, {2, 4, static_cast<float>(std::log(0.5))}};
        }
        dnn_trainer<net_type, adam> trainer(net, adam(0, 0.9, 0.999));
        trainer.set_learning_rate(0.05);
        trainer.set_mini_batch_size(4);
        for (int step = 0; step < 800; ++step)
            trainer.train_one_step(x, y);
        trainer.get_net();
        resizable_tensor in;
        net.to_tensor(x.begin(), x.begin() + 1, in);
        net.forward(in);
        const tensor& z = net.subnet().get_output();
        double chunk[2] = {0, 0};
        for (long p = 0; p < 4; ++p)
        {
            double sum = 0;
            for (long c = 0; c < 6; ++c)
                sum += std::exp(z.host()[tensor_index(z, 0, 0, p, c)]);
            chunk[p / 2] += z.host()[tensor_index(z, 0, 0, p, static_cast<long>(y[0].hard(p)))] - std::log(sum);
        }
        dlog << LINFO << "chunk probabilities learned: " << std::exp(chunk[0]) << " and " << std::exp(chunk[1]);
        DLIB_TEST_MSG(std::abs(chunk[0] - std::log(0.25)) < 0.05, std::exp(chunk[0]));
        DLIB_TEST_MSG(std::abs(chunk[1] - std::log(0.5)) < 0.05, std::exp(chunk[1]));
    }

    class test_language_model_data_tester : public tester
    {
    public:
        test_language_model_data_tester() :
            tester("test_language_model_data",
                   "Runs tests on the corpus preparation tools of language_model_data.h, and on the "
                   "distillation between tokenizers of distillation_traces.h.")
        {}

        void perform_test() override
        {
            test_language_identification();
            test_text_quality();
            test_corpus_format();
            test_near_duplicates();
            test_alignment();
            test_chunk_gradient();
            test_chunk_rules();
            test_scoring_windows();
            test_loss_layer();
            test_training();
        }
    } a;
}
