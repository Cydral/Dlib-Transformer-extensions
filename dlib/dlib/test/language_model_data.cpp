// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.

#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <dlib/data_io/language_model_data.h>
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

    class test_language_model_data_tester : public tester
    {
    public:
        test_language_model_data_tester() :
            tester("test_language_model_data",
                   "Runs tests on the corpus preparation tools of language_model_data.h.")
        {}

        void perform_test() override
        {
            test_language_identification();
            test_text_quality();
            test_corpus_format();
        }
    } a;
}
