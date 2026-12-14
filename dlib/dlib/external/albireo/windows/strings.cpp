// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.

#include "strings.h"

#include <cstring>
#include <map>
#include <string>

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include "../common/platform.h"

namespace albireo
{

    namespace
    {
        struct entry
        {
            const char* key;
            const char* text[5];   // en, fr, de, it, es
        };

        // The texts of the tray and of the installer.  {name} marks a value given at use.
        const entry entries[] = {
            { "tray_open", { "Open Albireo", "Ouvrir Albireo", "Albireo öffnen", "Apri Albireo", "Abrir Albireo" } },
            { "tray_models", { "Models…", "Modèles…", "Modelle…", "Modelli…", "Modelos…" } },
            { "tray_host", { "This computer…", "Cet ordinateur…", "Dieser Computer…", "Questo computer…",
                "Este equipo…" } },
            { "tray_accel", { "Accelerator", "Accélérateur", "Beschleuniger", "Acceleratore", "Acelerador" } },
            { "accel_auto", { "Automatic", "Automatique", "Automatisch", "Automatico", "Automático" } },
            { "accel_none", { "Processor only", "Processeur uniquement", "Nur Prozessor", "Solo processore",
                "Solo procesador" } },
            // A device of an engine: {k} its kind, {n} the names of its devices, {r} its runtime.
            { "accel_choice", { "{k} {n} ({r})", "{k} {n} ({r})", "{k} {n} ({r})", "{k} {n} ({r})",
                "{k} {n} ({r})" } },
            { "accel_choice_plain", { "{k} ({r})", "{k} ({r})", "{k} ({r})", "{k} ({r})", "{k} ({r})" } },
            { "device_gpu", { "GPU", "GPU", "GPU", "GPU", "GPU" } },
            { "device_npu", { "NPU", "NPU", "NPU", "NPU", "NPU" } },
            { "device_both", { "NPU + GPU", "NPU + GPU", "NPU + GPU", "NPU + GPU", "NPU + GPU" } },
            { "device_cpu", { "Processor", "Processeur", "Prozessor", "Processore", "Procesador" } },
            { "accel_cannot_run", { "{r} cannot run here: {why}", "{r} ne peut pas fonctionner ici : {why}",
                "{r} kann hier nicht laufen: {why}", "{r} non può funzionare qui: {why}",
                "{r} no puede funcionar aquí: {why}" } },
            { "accel_left_out", { "{r} left devices out: {m}", "{r} a écarté des périphériques : {m}",
                "{r} hat Geräte ausgelassen: {m}", "{r} ha escluso dei dispositivi: {m}",
                "{r} dejó fuera dispositivos: {m}" } },
            { "accel_measure", { "Measure the engines", "Mesurer les moteurs", "Engines messen", "Misura i motori",
                "Medir los motores" } },
            { "accel_not_installed", { "No accelerator engine installed: OpenVINO (Intel NPU and graphics) or CUDA "
                "(NVIDIA)", "Aucun moteur d'accélération installé : OpenVINO (NPU et graphique Intel) ou CUDA (NVIDIA)",
                "Keine Beschleuniger-Engine installiert: OpenVINO (Intel-NPU und -Grafik) oder CUDA (NVIDIA)",
                "Nessun motore di accelerazione installato: OpenVINO (NPU e grafica Intel) o CUDA (NVIDIA)",
                "Ningún motor de aceleración instalado: OpenVINO (NPU y gráficos Intel) o CUDA (NVIDIA)" } },
            { "tray_updates", { "Check for updates", "Rechercher des mises à jour", "Nach Updates suchen",
                "Cerca aggiornamenti", "Buscar actualizaciones" } },
            { "tray_install_update", { "Install version {v} and restart", "Installer la version {v} et redémarrer",
                "Version {v} installieren und neu starten", "Installa la versione {v} e riavvia",
                "Instalar la versión {v} y reiniciar" } },
            { "tray_update_unreachable", { "Update website unreachable…", "Site des mises à jour injoignable…",
                "Update-Website nicht erreichbar…", "Sito degli aggiornamenti irraggiungibile…",
                "Sitio de actualizaciones inaccesible…" } },
            { "tray_update_unpublished", { "Update not online yet…", "Mise à jour pas encore en ligne…",
                "Update noch nicht online…", "Aggiornamento non ancora online…", "Actualización aún no publicada…" } },
            { "tray_update_failed", { "Update failed…", "Échec de la mise à jour…", "Update fehlgeschlagen…",
                "Aggiornamento non riuscito…", "La actualización falló…" } },
            { "tray_update_later", { "Albireo checks again by itself, sooner when the website could not be reached. "
                "\"Check for updates\" tries again at once.",
                "Albireo vérifie de nouveau de lui-même, plus tôt quand le site n'a pas pu être joint. "
                "« Rechercher des mises à jour » réessaie tout de suite.",
                "Albireo prüft von selbst erneut, früher, wenn die Website nicht erreichbar war. "
                "„Nach Updates suchen“ versucht es sofort erneut.",
                "Albireo ricontrolla da solo, prima se il sito non era raggiungibile. "
                "«Cerca aggiornamenti» riprova subito.",
                "Albireo vuelve a comprobarlo por sí mismo, antes si no se pudo acceder al sitio. "
                "«Buscar actualizaciones» lo intenta de nuevo al instante." } },
            { "tray_service", { "Service management", "Gestion du service", "Dienstverwaltung",
                "Gestione del servizio", "Gestión del servicio" } },
            { "tray_restart", { "Restart", "Redémarrer", "Neu starten", "Riavvia", "Reiniciar" } },
            { "tray_stop_service", { "Stop", "Arrêter", "Beenden", "Arresta", "Detener" } },
            { "tray_start_service", { "Start", "Démarrer", "Starten", "Avvia", "Iniciar" } },
            { "tray_service_auto", { "Starts with Windows", "Démarre avec Windows", "Startet mit Windows",
                "Si avvia con Windows", "Se inicia con Windows" } },
            { "tray_service_manual", { "Starts from this icon only", "Démarre depuis cette icône seulement",
                "Startet nur über dieses Symbol", "Si avvia solo da questa icona",
                "Se inicia solo desde este icono" } },
            { "tray_service_disabled", { "Disabled by an administrator", "Désactivé par un administrateur",
                "Von einem Administrator deaktiviert", "Disattivato da un amministratore",
                "Desactivado por un administrador" } },
            { "tray_stop_confirm", { "Stop the Albireo service? The answers in progress end, and the service no longer "
                "starts with Windows until you start it again from this icon.",
                "Arrêter le service Albireo ? Les réponses en cours s'arrêtent, et le service ne démarre plus avec "
                "Windows tant que vous ne le démarrez pas depuis cette icône.",
                "Den Albireo-Dienst beenden? Laufende Antworten enden, und der Dienst startet nicht mehr mit Windows, "
                "bis Sie ihn über dieses Symbol wieder starten.",
                "Arrestare il servizio Albireo? Le risposte in corso si interrompono e il servizio non si avvia più "
                "con Windows finché non lo avviate di nuovo da questa icona.",
                "¿Detener el servicio Albireo? Las respuestas en curso terminan y el servicio ya no se inicia con "
                "Windows hasta que lo vuelva a iniciar desde este icono." } },
            { "tray_docs", { "Interface documentation", "Documentation de l'interface",
                "Dokumentation der Schnittstelle", "Documentazione dell'interfaccia",
                "Documentación de la interfaz" } },
            { "tray_about", { "About Albireo", "À propos d'Albireo", "Über Albireo", "Informazioni su Albireo",
                "Acerca de Albireo" } },
            { "tray_quit", { "Close the notification icon", "Fermer l'icône de notification",
                "Infobereich-Symbol schließen", "Chiudi l'icona di notifica", "Cerrar el icono de notificación" } },
            // The second line of the tooltip, under the product and its version.
            { "tip_off", { "the service does not answer", "le service ne répond pas", "der Dienst antwortet nicht",
                "il servizio non risponde", "el servicio no responde" } },
            { "tip_starting", { "the service is starting", "démarrage du service", "der Dienst startet",
                "avvio del servizio", "el servicio se está iniciando" } },
            { "tip_stopping", { "the service is stopping", "arrêt du service", "der Dienst wird beendet",
                "arresto del servizio", "el servicio se está deteniendo" } },
            { "tip_stopped", { "the service is stopped", "le service est arrêté", "der Dienst ist beendet",
                "il servizio è arrestato", "el servicio está detenido" } },
            { "tip_stopped_manual", { "the service is stopped until started from this icon",
                "le service est arrêté jusqu'à son démarrage depuis cette icône",
                "der Dienst ist beendet, bis er über dieses Symbol gestartet wird",
                "il servizio è arrestato finché non viene avviato da questa icona",
                "el servicio está detenido hasta que se inicie desde este icono" } },
            // An update being installed ({v} its version, {p} the percentage of the copy of the programs).
            { "tip_updating", { "installing version {v}", "installation de la version {v}",
                "Version {v} wird installiert", "installazione della versione {v}", "instalando la versión {v}" } },
            { "tip_update_stopping", { "installing version {v}: the service stops",
                "installation de la version {v} : arrêt du service",
                "Version {v} wird installiert: Der Dienst wird beendet",
                "installazione della versione {v}: arresto del servizio",
                "instalando la versión {v}: el servicio se detiene" } },
            { "tip_update_copying", { "installing version {v}: copy of the programs, {p} %",
                "installation de la version {v} : copie des programmes, {p} %",
                "Version {v} wird installiert: Kopieren der Programme, {p} %",
                "installazione della versione {v}: copia dei programmi, {p} %",
                "instalando la versión {v}: copia de los programas, {p} %" } },
            { "tip_update_configuring", { "installing version {v}: configuration",
                "installation de la version {v} : configuration", "Version {v} wird installiert: Einrichtung",
                "installazione della versione {v}: configurazione", "instalando la versión {v}: configuración" } },
            { "tip_update_starting", { "installing version {v}: start of the new service",
                "installation de la version {v} : démarrage du nouveau service",
                "Version {v} wird installiert: Start des neuen Dienstes",
                "installazione della versione {v}: avvio del nuovo servizio",
                "instalando la versión {v}: inicio del nuevo servicio" } },
            { "tip_update_ready", { "update {v} ready", "mise à jour {v} prête", "Update {v} bereit",
                "aggiornamento {v} pronto", "actualización {v} lista" } },
            // The engine of the inference that runs ({e} its name) and its state.
            { "tip_engine", { "engine {e}", "moteur {e}", "Engine {e}", "motore {e}", "motor {e}" } },
            { "tip_no_engine", { "no engine started", "aucun moteur démarré", "keine Engine gestartet",
                "nessun motore avviato", "ningún motor iniciado" } },
            { "tip_no_model", { "no active model", "aucun modèle actif", "kein aktives Modell", "nessun modello attivo",
                "ningún modelo activo" } },
            { "tip_loading", { "loading the model", "chargement du modèle", "Modell wird geladen",
                "caricamento del modello", "cargando el modelo" } },
            { "tip_active", { "{n} active requests", "{n} requêtes actives", "{n} aktive Anfragen",
                "{n} richieste attive", "{n} solicitudes activas" } },
            { "tip_idle", { "ready", "prêt", "bereit", "pronto", "listo" } },
            { "tip_offline", { "offline", "hors ligne", "offline", "offline", "sin conexión" } },
            { "tokens_s", { "{n} tokens/s", "{n} jetons/s", "{n} Token/s", "{n} token/s", "{n} tokens/s" } },
            { "notify_update_title", { "Update ready", "Mise à jour prête", "Update bereit", "Aggiornamento pronto",
                "Actualización lista" } },
            { "notify_update_text", { "Albireo {v} is downloaded. It will be installed at the next restart.",
                "Albireo {v} est téléchargé. Il sera installé au prochain redémarrage.",
                "Albireo {v} ist heruntergeladen. Es wird beim nächsten Neustart installiert.",
                "Albireo {v} è stato scaricato. Verrà installato al prossimo riavvio.",
                "Albireo {v} se ha descargado. Se instalará en el próximo reinicio." } },
            { "notify_uptodate", { "Albireo is up to date.", "Albireo est à jour.",
                "Albireo ist auf dem neuesten Stand.", "Albireo è aggiornato.", "Albireo está actualizado." } },
            { "notify_update_error", { "The update check failed: {e}", "La recherche de mise à jour a échoué : {e}",
                "Die Update-Suche ist fehlgeschlagen: {e}", "La ricerca di aggiornamenti non è riuscita: {e}",
                "La búsqueda de actualizaciones falló: {e}" } },
            // An update made by the installer out of sight that failed ({v} the version it brought,
            // {o} the version in place, {e} the error).
            { "notify_update_failed_title", { "Update failed", "Échec de la mise à jour",
                "Aktualisierung fehlgeschlagen", "Aggiornamento non riuscito", "Actualización fallida" } },
            { "notify_update_rolled_back", { "The update to version {v} failed and Albireo {o} was put back in "
                "place: {e}", "La mise à jour vers la version {v} a échoué et Albireo {o} a été remis en place : {e}",
                "Die Aktualisierung auf Version {v} ist fehlgeschlagen, Albireo {o} wurde wiederhergestellt: {e}",
                "L'aggiornamento alla versione {v} non è riuscito ed è stato ripristinato Albireo {o}: {e}",
                "La actualización a la versión {v} falló y se restableció Albireo {o}: {e}" } },
            { "notify_update_failed", { "The update to version {v} failed: {e}",
                "La mise à jour vers la version {v} a échoué : {e}",
                "Die Aktualisierung auf Version {v} ist fehlgeschlagen: {e}",
                "L'aggiornamento alla versione {v} non è riuscito: {e}",
                "La actualización a la versión {v} falló: {e}" } },
            { "notify_installed", { "{m} is installed.", "{m} est installé.", "{m} ist installiert.",
                "{m} è installato.", "{m} está instalado." } },
            { "notify_failed", { "The download of {m} failed: {e}", "Le téléchargement de {m} a échoué : {e}",
                "Der Download von {m} ist fehlgeschlagen: {e}", "Il download di {m} non è riuscito: {e}",
                "La descarga de {m} falló: {e}" } },
            { "notify_service_down", { "The Albireo service does not answer.", "Le service Albireo ne répond pas.",
                "Der Albireo-Dienst antwortet nicht.", "Il servizio Albireo non risponde.",
                "El servicio Albireo no responde." } },
            { "notify_service_stopped", { "The Albireo service is stopped: start it from the menu of this icon.",
                "Le service Albireo est arrêté : démarrez-le depuis le menu de cette icône.",
                "Der Albireo-Dienst ist beendet: Starten Sie ihn über das Menü dieses Symbols.",
                "Il servizio Albireo è arrestato: avviatelo dal menu di questa icona.",
                "El servicio Albireo está detenido: inícielo desde el menú de este icono." } },
            { "notify_measures", { "The engines are measured: {r}", "Les moteurs sont mesurés : {r}",
                "Die Engines sind gemessen: {r}", "I motori sono stati misurati: {r}",
                "Los motores están medidos: {r}" } },
            { "notify_restarting", { "Albireo restarts.", "Albireo redémarre.", "Albireo startet neu.",
                "Albireo si riavvia.", "Albireo se reinicia." } },
            // The installation of an update asked from the menu, then the icon of the new version once it runs.
            { "notify_update_installing", { "Albireo installs version {v}: the service stops for a few minutes, then "
                "starts again by itself.", "Albireo installe la version {v} : le service s'arrête quelques minutes, "
                "puis redémarre de lui-même.", "Albireo installiert Version {v}: Der Dienst hält einige Minuten an "
                "und startet dann von selbst neu.", "Albireo installa la versione {v}: il servizio si ferma per "
                "qualche minuto, poi riparte da solo.", "Albireo instala la versión {v}: el servicio se detiene unos "
                "minutos y luego se reinicia por sí solo." } },
            { "notify_updated_title", { "Albireo updated", "Albireo mis à jour", "Albireo aktualisiert",
                "Albireo aggiornato", "Albireo actualizado" } },
            { "notify_updated_text", { "Albireo {v} runs, in place of version {o}.",
                "Albireo {v} est en service, à la place de la version {o}.",
                "Albireo {v} läuft anstelle von Version {o}.", "Albireo {v} è in funzione al posto della versione {o}.",
                "Albireo {v} está en marcha en lugar de la versión {o}." } },
            { "notify_copilot_refused", { "GitHub Copilot refuses the token of the relay: sign in again on the "
                "External relay page of the Models window.", "GitHub Copilot refuse le jeton du relais : reconnectez "
                "le compte depuis la page Relais externe de la fenêtre Modèles.", "GitHub Copilot lehnt das Token "
                "des Relais ab: Melden Sie das Konto auf der Seite Externes Relais des Fensters Modelle erneut an.",
                "GitHub Copilot rifiuta il token dell'inoltro: accedi di nuovo con l'account dalla pagina Inoltro "
                "esterno della finestra Modelli.", "GitHub Copilot rechaza el token del relé: vuelva a iniciar "
                "sesión con la cuenta desde la página Relé externo de la ventana Modelos." } },

            { "models_title", { "Albireo models", "Modèles d'Albireo", "Albireo-Modelle", "Modelli di Albireo",
                "Modelos de Albireo" } },
            { "models_intro", {
                "Up to three models answer, one per function; a function without a model uses the general model, "
                "else the model that comes with Albireo. The inputs of a model decide the attachments of the web "
                "application; the document search has its own embedding model.",
                "Jusqu'à trois modèles répondent, un par fonction ; une fonction sans modèle utilise le modèle "
                "général, sinon le modèle livré avec Albireo. Les entrées d'un modèle décident des pièces jointes "
                "de l'application web ; la recherche documentaire a son propre modèle d'embeddings.",
                "Bis zu drei Modelle antworten, eines pro Funktion; eine Funktion ohne Modell verwendet das "
                "allgemeine Modell, sonst das mit Albireo gelieferte Modell. Die Eingaben eines Modells bestimmen "
                "die Anhänge der Webanwendung; die Dokumentensuche hat ihr eigenes Embedding-Modell.",
                "Fino a tre modelli rispondono, uno per funzione; una funzione senza modello usa il modello generale, "
                "altrimenti il modello fornito con Albireo. Gli ingressi di un modello decidono gli allegati "
                "dell'applicazione web; la ricerca nei documenti ha il proprio modello di embedding.",
                "Hasta tres modelos responden, uno por función; una función sin modelo usa el modelo general, si no "
                "el modelo incluido con Albireo. Las entradas de un modelo deciden los adjuntos de la aplicación "
                "web; la búsqueda en documentos tiene su propio modelo de embeddings." } },
            /*
                The models that suit the hardware of this computer (host/model_fit.h), in bold and in blue:
                the line under the introduction, then the line of the details of a model ({m} the memory
                of the card or of the computer).
            */
            { "models_suited", { "The models in bold and in blue suit the hardware of this computer.",
                "Les modèles en gras et en bleu conviennent au matériel de cet ordinateur.",
                "Die Modelle in fettem Blau passen zur Hardware dieses Computers.",
                "I modelli in grassetto blu sono adatti all'hardware di questo computer.",
                "Los modelos en negrita y en azul se adaptan al hardware de este equipo." } },
            { "lbl_fit", { "On this computer", "Sur cet ordinateur", "Auf diesem Computer", "Su questo computer",
                "En este equipo" } },
            { "fit_card", { "suited, the graphics card holds it whole ({m})",
                "adapté, la carte graphique le tient entier ({m})", "geeignet, die Grafikkarte fasst es ganz ({m})",
                "adatto, la scheda grafica lo contiene per intero ({m})",
                "adecuado, la tarjeta gráfica lo contiene entero ({m})" } },
            { "fit_memory", { "suited, the memory holds it and reads it fast enough ({m})",
                "adapté, la mémoire le tient et le lit assez vite ({m})",
                "geeignet, der Arbeitsspeicher fasst es und liest es schnell genug ({m})",
                "adatto, la memoria lo contiene e lo legge abbastanza in fretta ({m})",
                "adecuado, la memoria lo contiene y lo lee lo bastante rápido ({m})" } },
            { "fit_too_slow", { "usable, its answers come slowly from the memory of this computer ({m})",
                "utilisable, ses réponses viennent lentement de la mémoire de cet ordinateur ({m})",
                "nutzbar, seine Antworten kommen langsam aus dem Arbeitsspeicher dieses Computers ({m})",
                "utilizzabile, le sue risposte arrivano lentamente dalla memoria di questo computer ({m})",
                "utilizable, sus respuestas llegan despacio desde la memoria de este equipo ({m})" } },
            { "fit_too_large", { "too large for the memory of this computer ({m})",
                "trop grand pour la mémoire de cet ordinateur ({m})",
                "zu groß für den Arbeitsspeicher dieses Computers ({m})",
                "troppo grande per la memoria di questo computer ({m})",
                "demasiado grande para la memoria de este equipo ({m})" } },
            // The tabs of the window of the models, and the relay to an external engine.
            { "tab_models", { "Models of this computer", "Modèles de cet ordinateur", "Modelle dieses Computers",
                "Modelli di questo computer", "Modelos de este equipo" } },
            { "tab_relay", { "External relay", "Relais externe", "Externes Relais", "Inoltro esterno",
                "Relé externo" } },
            { "relay_intro", {
                "The relay sends the discussions that ask for it to an external engine, through the service, which "
                "keeps the address and the key. The web application shows it with a red open padlock: those "
                "discussions leave this computer, without the agent mode and the web access.",
                "Le relais envoie les discussions qui le demandent à un moteur externe, par le service, qui garde "
                "l'adresse et la clé. L'application web le montre par un cadenas ouvert rouge : ces discussions "
                "quittent cet ordinateur, sans le mode agent ni l'accès web.",
                "Das Relais sendet die Unterhaltungen, die es verlangen, über den Dienst an eine externe Engine; "
                "der Dienst behält Adresse und Schlüssel. Die Webanwendung zeigt es mit einem roten offenen "
                "Vorhängeschloss: Diese Unterhaltungen verlassen den Computer, ohne Agentenmodus und Webzugriff.",
                "L'inoltro invia le conversazioni che lo chiedono a un motore esterno, tramite il servizio, che "
                "conserva l'indirizzo e la chiave. L'applicazione web lo mostra con un lucchetto aperto rosso: "
                "quelle conversazioni lasciano il computer, senza la modalità agente né l'accesso web.",
                "El relé envía las conversaciones que lo piden a un motor externo, a través del servicio, que "
                "guarda la dirección y la clave. La aplicación web lo muestra con un candado abierto rojo: esas "
                "conversaciones salen de este equipo, sin el modo agente ni el acceso web." } },
            { "relay_enabled", { "Turn on the relay", "Activer le relais", "Relais einschalten", "Attiva l'inoltro",
                "Activar el relé" } },
            { "relay_provider", { "Provider", "Fournisseur", "Anbieter", "Fornitore", "Proveedor" } },
            { "relay_provider_openai", { "OpenAI API (Standard)", "OpenAI API (Standard)", "OpenAI API (Standard)",
                "OpenAI API (Standard)", "OpenAI API (Standard)" } },
            { "relay_provider_chatgpt", { "ChatGPT (OpenAI)", "ChatGPT (OpenAI)", "ChatGPT (OpenAI)",
                "ChatGPT (OpenAI)", "ChatGPT (OpenAI)" } },
            { "relay_provider_ollama", { "Ollama (cloud)", "Ollama (cloud)", "Ollama (Cloud)", "Ollama (cloud)",
                "Ollama (nube)" } },
            { "relay_provider_claude", { "Claude (Anthropic)", "Claude (Anthropic)", "Claude (Anthropic)",
                "Claude (Anthropic)", "Claude (Anthropic)" } },
            { "relay_provider_copilot", { "GitHub Copilot", "GitHub Copilot", "GitHub Copilot", "GitHub Copilot",
                "GitHub Copilot" } },
            { "relay_provider_foundry", { "Foundry AI (Microsoft)", "Foundry AI (Microsoft)", "Foundry AI (Microsoft)",
                "Foundry AI (Microsoft)", "Foundry AI (Microsoft)" } },
            // GitHub Copilot: its account, its sign-in through GitHub, its token and its models.
            { "relay_copilot_account", { "GitHub account", "Compte GitHub", "GitHub-Konto", "Account GitHub",
                "Cuenta de GitHub" } },
            { "relay_copilot_signed_in", { "Signed in as {u}", "Connecté en tant que {u}", "Angemeldet als {u}",
                "Accesso effettuato come {u}", "Sesión iniciada como {u}" } },
            { "relay_copilot_token_only", { "A token is given", "Un jeton est fourni", "Ein Token ist angegeben",
                "È fornito un token", "Se ha indicado un token" } },
            { "relay_copilot_signed_out", { "Not signed in", "Non connecté", "Nicht angemeldet",
                "Accesso non effettuato", "Sin sesión iniciada" } },
            { "relay_copilot_refused", { "Token refused by GitHub: sign in again",
                "Jeton refusé par GitHub : reconnectez-vous", "Token von GitHub abgelehnt: Melden Sie sich erneut an",
                "Token rifiutato da GitHub: accedi di nuovo", "Token rechazado por GitHub: vuelva a iniciar sesión" } },
            { "relay_copilot_client", { "GitHub application (client ID)", "Application GitHub (client ID)",
                "GitHub-Anwendung (Client-ID)", "Applicazione GitHub (client ID)",
                "Aplicación de GitHub (client ID)" } },
            { "relay_copilot_token", { "Token (instead of signing in)", "Jeton (à la place de la connexion)",
                "Token (statt der Anmeldung)", "Token (al posto dell'accesso)",
                "Token (en lugar de iniciar sesión)" } },
            // The model of the settings ({m}) that the list of the account no longer gives.
            { "relay_copilot_unlisted", { "{m} is no longer among the models of the account: the model selected "
                "replaces it when the relay is saved.",
                "{m} ne figure plus parmi les modèles du compte : le modèle sélectionné le remplace à "
                "l'enregistrement du relais.",
                "{m} ist nicht mehr unter den Modellen des Kontos: Das ausgewählte Modell ersetzt es beim Speichern "
                "des Relais.",
                "{m} non è più tra i modelli dell'account: il modello selezionato lo sostituisce al salvataggio "
                "dell'inoltro.",
                "{m} ya no figura entre los modelos de la cuenta: el modelo seleccionado lo sustituye al guardar el "
                "relé." } },
            { "relay_copilot_note", { "The requests count against the Copilot plan of the account, at the rate GitHub "
                "sets for each model.",
                "Les requêtes sont décomptées sur l'abonnement Copilot du compte, au taux que GitHub fixe pour chaque "
                "modèle.",
                "Die Anfragen werden auf das Copilot-Abonnement des Kontos angerechnet, zu dem Satz, den GitHub für "
                "jedes Modell festlegt.",
                "Le richieste sono conteggiate sull'abbonamento Copilot dell'account, alla tariffa che GitHub "
                "stabilisce per ogni modello.",
                "Las solicitudes se descuentan del plan de Copilot de la cuenta, a la tarifa que GitHub fija para cada "
                "modelo." } },
            { "relay_copilot_starting", { "Asking GitHub for a code…", "Demande d'un code à GitHub…",
                "GitHub wird um einen Code gebeten…", "Richiesta di un codice a GitHub…",
                "Solicitando un código a GitHub…" } },
            { "relay_copilot_code", { "Type the code {c} on the page of GitHub that opened in the browser ({u}); the "
                "code is in the clipboard.",
                "Saisissez le code {c} sur la page de GitHub ouverte dans le navigateur ({u}) ; le code est dans le "
                "presse-papiers.",
                "Geben Sie den Code {c} auf der GitHub-Seite ein, die sich im Browser geöffnet hat ({u}); der Code "
                "ist in der Zwischenablage.",
                "Digitate il codice {c} nella pagina di GitHub aperta nel browser ({u}); il codice è negli appunti.",
                "Escriba el código {c} en la página de GitHub abierta en el navegador ({u}); el código está en el "
                "portapapeles." } },
            { "relay_copilot_waiting", { "Waiting for the code {c} on GitHub ({m} min left)…",
                "En attente du code {c} sur GitHub (encore {m} min)…",
                "Warten auf den Code {c} bei GitHub (noch {m} Min.)…",
                "In attesa del codice {c} su GitHub (ancora {m} min)…",
                "Esperando el código {c} en GitHub (quedan {m} min)…" } },
            { "relay_copilot_done", { "Signed in to GitHub Copilot as {u}.",
                "Connecté à GitHub Copilot en tant que {u}.",
                "Bei GitHub Copilot angemeldet als {u}.", "Accesso a GitHub Copilot effettuato come {u}.",
                "Sesión iniciada en GitHub Copilot como {u}." } },
            { "relay_copilot_done_anonymous", { "Signed in to GitHub Copilot.", "Connecté à GitHub Copilot.",
                "Bei GitHub Copilot angemeldet.", "Accesso a GitHub Copilot effettuato.",
                "Sesión iniciada en GitHub Copilot." } },
            { "relay_copilot_out", { "Signed out of GitHub Copilot: the token is deleted.",
                "Déconnecté de GitHub Copilot : le jeton est supprimé.",
                "Von GitHub Copilot abgemeldet: Das Token ist gelöscht.",
                "Disconnesso da GitHub Copilot: il token è eliminato.",
                "Sesión cerrada en GitHub Copilot: el token se ha eliminado." } },
            // Foundry AI (Microsoft Foundry): the endpoint of a resource, its key and the models it deploys.
            { "relay_foundry_url", { "Endpoint", "Point de terminaison", "Endpunkt", "Endpoint",
                "Punto de conexión" } },
            { "relay_foundry_hint", { "The endpoint and the keys of the resource are on its page in the Azure portal "
                "or in the Foundry portal; once both are given, the list offers the models deployed on the resource, "
                "with their traits.",
                "Le point de terminaison et les clés de la ressource figurent sur sa page dans le portail Azure ou "
                "dans le portail Foundry ; une fois les deux saisis, la liste propose les modèles déployés sur la "
                "ressource, avec leurs caractéristiques.",
                "Endpunkt und Schlüssel der Ressource stehen auf ihrer Seite im Azure-Portal oder im Foundry-Portal; "
                "sind beide angegeben, bietet die Liste die auf der Ressource bereitgestellten Modelle mit ihren "
                "Merkmalen an.",
                "L'endpoint e le chiavi della risorsa si trovano nella sua pagina del portale di Azure o del portale "
                "Foundry; una volta indicati entrambi, l'elenco propone i modelli distribuiti sulla risorsa, con le "
                "loro caratteristiche.",
                "El punto de conexión y las claves del recurso figuran en su página del portal de Azure o del portal "
                "de Foundry; una vez indicados ambos, la lista ofrece los modelos implementados en el recurso, con "
                "sus características." } },
            // The model that a deployment of the resource serves ({m}), whose name the list gives.
            { "relay_foundry_deployed", { "Deployed model: {m}", "Modèle déployé : {m}", "Bereitgestelltes Modell: {m}",
                "Modello distribuito: {m}", "Modelo implementado: {m}" } },
            { "relay_foundry_unknown", { "Deployed model: {m}, whose traits Albireo does not know; give them below.",
                "Modèle déployé : {m}, dont Albireo ne connaît pas les caractéristiques ; indiquez-les ci-dessous.",
                "Bereitgestelltes Modell: {m}, dessen Merkmale Albireo nicht kennt; geben Sie sie unten an.",
                "Modello distribuito: {m}, di cui Albireo non conosce le caratteristiche; indicarle qui sotto.",
                "Modelo implementado: {m}, cuyas características Albireo no conoce; indíquelas abajo." } },
            { "relay_foundry_note", { "Azure bills the tokens of each request to the subscription of the resource, at "
                "the price of the model and of the deployment type.",
                "Azure facture les jetons de chaque requête à l'abonnement de la ressource, au prix du modèle et du "
                "type de déploiement.",
                "Azure rechnet die Token jeder Anfrage über das Abonnement der Ressource ab, zum Preis des Modells "
                "und des Bereitstellungstyps.",
                "Azure addebita i token di ogni richiesta all'abbonamento della risorsa, al prezzo del modello e del "
                "tipo di distribuzione.",
                "Azure factura los tokens de cada solicitud a la suscripción del recurso, al precio del modelo y del "
                "tipo de implementación." } },
            { "relay_foundry_test_ok", { "The resource answers: {n} deployed models.", "La ressource répond : {n} "
                "modèles déployés.", "Die Ressource antwortet: {n} bereitgestellte Modelle.",
                "La risorsa risponde: {n} modelli distribuiti.", "El recurso responde: {n} modelos implementados." } },
            { "relay_foundry_unlisted", { "{m} is not among its deployed models.", "{m} ne figure pas parmi ses "
                "modèles déployés.", "{m} ist nicht unter ihren bereitgestellten Modellen.",
                "{m} non è tra i suoi modelli distribuiti.", "{m} no figura entre sus modelos implementados." } },
            { "relay_url", { "Address of the interface", "Adresse de l'interface", "Adresse der Schnittstelle",
                "Indirizzo dell'interfaccia", "Dirección de la interfaz" } },
            { "relay_auth", { "Authentication", "Authentification", "Authentifizierung", "Autenticazione",
                "Autenticación" } },
            { "relay_auth_key", { "Key", "Clé", "Schlüssel", "Chiave", "Clave" } },
            { "relay_auth_basic", { "User and password", "Utilisateur et mot de passe", "Benutzer und Passwort",
                "Utente e password", "Usuario y contraseña" } },
            { "relay_auth_none", { "None", "Aucune", "Keine", "Nessuna", "Ninguna" } },
            { "relay_user", { "User", "Utilisateur", "Benutzer", "Utente", "Usuario" } },
            { "relay_key", { "Key", "Clé", "Schlüssel", "Chiave", "Clave" } },
            { "relay_password", { "Password", "Mot de passe", "Passwort", "Password", "Contraseña" } },
            { "relay_model", { "Available models", "Modèles disponibles", "Verfügbare Modelle", "Modelli disponibili",
                "Modelos disponibles" } },
            { "relay_context", { "Context window (tokens)", "Fenêtre de contexte (jetons)", "Kontextfenster (Token)",
                "Finestra di contesto (token)", "Ventana de contexto (tokens)" } },
            { "relay_output", { "Tokens of an answer at most", "Jetons d'une réponse au plus",
                "Höchstens Token einer Antwort", "Token di una risposta al massimo",
                "Tokens máximos por respuesta" } },
            { "relay_images", { "The model reads images", "Le modèle lit les images", "Das Modell liest Bilder",
                "Il modello legge le immagini", "El modelo lee imágenes" } },
            { "relay_reasoning", { "The model takes a reasoning effort", "Le modèle prend un effort de réflexion",
                "Das Modell nimmt einen Denkaufwand an", "Il modello accetta uno sforzo di ragionamento",
                "El modelo acepta un esfuerzo de razonamiento" } },
            { "relay_traits", { "Context: {c} tokens · Answer: {o} tokens",
                "Contexte : {c} jetons · Réponse : {o} jetons",
                "Kontext: {c} Token · Antwort: {o} Token", "Contesto: {c} token · Risposta: {o} token",
                "Contexto: {c} tokens · Respuesta: {o} tokens" } },
            { "relay_traits_images", { "Images:", "Images :", "Bilder:", "Immagini:", "Imágenes:" } },
            { "relay_traits_reasoning", { "Reasoning:", "Réflexion :", "Denken:", "Ragionamento:", "Razonamiento:" } },
            { "relay_yes", { "yes", "oui", "ja", "sì", "sí" } },
            { "relay_no", { "no", "non", "nein", "no", "no" } },
            { "relay_http_warning", { "Over http://, the key or the password crosses the network in clear.",
                "En http://, la clé ou le mot de passe traverse le réseau en clair.",
                "Über http:// geht der Schlüssel oder das Passwort unverschlüsselt durch das Netzwerk.",
                "Con http://, la chiave o la password attraversa la rete in chiaro.",
                "Con http://, la clave o la contraseña cruza la red sin cifrar." } },
            { "relay_ollama_note", { "Each request is paid per token with the credits of the account.",
                "Chaque requête est payée au jeton avec les crédits du compte.",
                "Jede Anfrage wird pro Token mit dem Guthaben des Kontos bezahlt.",
                "Ogni richiesta è pagata a token con i crediti dell'account.",
                "Cada solicitud se paga por token con los créditos de la cuenta." } },
            { "relay_chatgpt_note", { "The key comes from the API platform of OpenAI, which bills each request per "
                "token, apart from a ChatGPT subscription.",
                "La clé vient de la plateforme API d'OpenAI, qui facture chaque requête au jeton, en dehors d'un "
                "abonnement ChatGPT.",
                "Der Schlüssel stammt von der API-Plattform von OpenAI, die jede Anfrage pro Token abrechnet, "
                "unabhängig von einem ChatGPT-Abonnement.",
                "La chiave proviene dalla piattaforma API di OpenAI, che fattura ogni richiesta a token, al di fuori "
                "di un abbonamento ChatGPT.",
                "La clave procede de la plataforma API de OpenAI, que factura cada solicitud por token, aparte de una "
                "suscripción a ChatGPT." } },
            { "relay_privacy", { "Before the texts leave, Pseudalis can replace their personal values; the answers get "
                "them back on this computer.",
                "Avant que les textes partent, Pseudalis peut remplacer leurs valeurs personnelles ; les réponses les "
                "retrouvent sur cet ordinateur.",
                "Bevor die Texte gehen, kann Pseudalis ihre persönlichen Werte ersetzen; die Antworten erhalten sie "
                "auf diesem Computer zurück.",
                "Prima che i testi partano, Pseudalis può sostituire i loro valori personali; le risposte li "
                "ritrovano su questo computer.",
                "Antes de que los textos salgan, Pseudalis puede sustituir sus valores personales; las respuestas los "
                "recuperan en este equipo." } },
            { "relay_pseudonymize", { "Pseudonymize the texts with Pseudalis (the images are described here)",
                "Pseudonymiser les textes avec Pseudalis (les images sont décrites ici)",
                "Texte mit Pseudalis pseudonymisieren (die Bilder werden hier beschrieben)",
                "Pseudonimizzare i testi con Pseudalis (le immagini sono descritte qui)",
                "Seudonimizar los textos con Pseudalis (las imágenes se describen aquí)" } },
            { "relay_tags", { "Send the tags of the values (their substitutes alone otherwise)",
                "Envoyer les balises des valeurs (leurs substituts seuls sinon)",
                "Die Markierungen der Werte senden (sonst nur ihre Ersatzwerte)",
                "Inviare i tag dei valori (altrimenti solo i loro sostituti)",
                "Enviar las etiquetas de los valores (si no, solo sus sustitutos)" } },
            { "relay_offline_note", { "Offline mode: only an engine of this computer or of the local network stays "
                "within reach; ChatGPT, Claude, Ollama, GitHub Copilot and Foundry AI need the Internet.",
                "Mode hors ligne : seul un moteur de cet ordinateur ou du réseau local reste joignable ; ChatGPT, "
                "Claude, Ollama, GitHub Copilot et Foundry AI demandent l'accès à Internet.",
                "Offlinemodus: Nur eine Engine dieses Computers oder des lokalen Netzwerks bleibt erreichbar; "
                "ChatGPT, Claude, Ollama, GitHub Copilot und Foundry AI benötigen das Internet.",
                "Modalità offline: resta raggiungibile solo un motore di questo computer o della rete locale; "
                "ChatGPT, Claude, Ollama, GitHub Copilot e Foundry AI richiedono Internet.",
                "Modo sin conexión: solo sigue accesible un motor de este equipo o de la red local; ChatGPT, Claude, "
                "Ollama, GitHub Copilot y Foundry AI necesitan Internet." } },
            { "relay_keep", { "Leave the substitutes in the answers, to check what leaves this computer",
                "Laisser les substituts dans les réponses, pour vérifier ce qui quitte cet ordinateur",
                "Ersatzwerte in den Antworten belassen, um zu prüfen, was diesen Computer verlässt",
                "Lasciare i sostituti nelle risposte, per verificare ciò che lascia questo computer",
                "Dejar los sustitutos en las respuestas, para comprobar lo que sale de este equipo" } },
            { "relay_pseudalis_found", { "Pseudalis answers on this computer.", "Pseudalis répond sur cet ordinateur.",
                "Pseudalis antwortet auf diesem Computer.", "Pseudalis risponde su questo computer.",
                "Pseudalis responde en este equipo." } },
            { "relay_pseudalis_missing", { "Pseudalis is not available ({r}): no text leaves pseudonymized without it.",
                "Pseudalis n'est pas disponible ({r}) : aucun texte ne part pseudonymisé sans lui.",
                "Pseudalis ist nicht verfügbar ({r}): Ohne es verlässt kein Text pseudonymisiert den Computer.",
                "Pseudalis non è disponibile ({r}): senza di esso nessun testo parte pseudonimizzato.",
                "Pseudalis no está disponible ({r}): sin él ningún texto sale seudonimizado." } },
            { "relay_pseudalis_not_installed", { "Pseudalis is not installed on this computer: no text leaves "
                "pseudonymized without it.",
                "Pseudalis n'est pas installé sur cet ordinateur : aucun texte ne part pseudonymisé sans lui.",
                "Pseudalis ist auf diesem Computer nicht installiert: Ohne es verlässt kein Text pseudonymisiert den "
                "Computer.",
                "Pseudalis non è installato su questo computer: senza di esso nessun testo parte pseudonimizzato.",
                "Pseudalis no está instalado en este equipo: sin él ningún texto sale seudonimizado." } },
            { "relay_pseudalis_no_authority", { "The local authority of Pseudalis is missing: reinstall Pseudalis; no "
                "text leaves pseudonymized without it.",
                "L'autorité locale de Pseudalis manque : réinstallez Pseudalis ; aucun texte ne part pseudonymisé "
                "sans elle.",
                "Die lokale Zertifizierungsstelle von Pseudalis fehlt: Installieren Sie Pseudalis neu; ohne sie "
                "verlässt kein Text pseudonymisiert den Computer.",
                "Manca l'autorità locale di Pseudalis: reinstallare Pseudalis; senza di essa nessun testo parte "
                "pseudonimizzato.",
                "Falta la autoridad local de Pseudalis: reinstale Pseudalis; sin ella ningún texto sale "
                "seudonimizado." } },
            { "relay_pseudalis_unprotected", { "The data folder of Pseudalis could be written by another account than "
                "the administrators: no text is sent to Pseudalis.",
                "Le dossier des données de Pseudalis peut être écrit par un autre compte que les administrateurs : "
                "aucun texte n'est envoyé à Pseudalis.",
                "Der Datenordner von Pseudalis kann von einem anderen Konto als den Administratoren beschrieben "
                "werden: Kein Text wird an Pseudalis gesendet.",
                "La cartella dei dati di Pseudalis può essere scritta da un account diverso dagli amministratori: "
                "nessun testo viene inviato a Pseudalis.",
                "La carpeta de datos de Pseudalis puede escribirla otra cuenta distinta de los administradores: "
                "ningún texto se envía a Pseudalis." } },
            { "relay_pseudalis_about", { "Pseudalis, the anonymization tool installed on this computer, finds the "
                "names, addresses, numbers and other personal values and replaces them with consistent substitutes "
                "before they leave. The service keeps the correspondence in memory only, never on disk, and puts the "
                "values back in the answers.",
                "Pseudalis, l'outil d'anonymisation installé sur cet ordinateur, repère les noms, adresses, numéros "
                "et autres valeurs personnelles et les remplace par des substituts cohérents avant l'envoi. Le "
                "service garde la correspondance en mémoire seulement, jamais sur disque, et rétablit les valeurs "
                "dans les réponses.",
                "Pseudalis, das auf diesem Computer installierte Anonymisierungswerkzeug, erkennt Namen, Adressen, "
                "Nummern und andere persönliche Werte und ersetzt sie vor dem Versand durch stimmige Ersatzwerte. "
                "Der Dienst hält die Zuordnung nur im Speicher, nie auf der Festplatte, und setzt die Werte in den "
                "Antworten wieder ein.",
                "Pseudalis, lo strumento di anonimizzazione installato su questo computer, individua nomi, "
                "indirizzi, numeri e altri valori personali e li sostituisce con sostituti coerenti prima "
                "dell'invio. Il servizio conserva la corrispondenza solo in memoria, mai su disco, e ripristina i "
                "valori nelle risposte.",
                "Pseudalis, la herramienta de anonimización instalada en este equipo, detecta nombres, direcciones, "
                "números y otros valores personales y los sustituye por sustitutos coherentes antes del envío. El "
                "servicio guarda la correspondencia solo en memoria, nunca en disco, y restablece los valores en las "
                "respuestas." } },
            { "btn_test", { "Test", "Tester", "Testen", "Prova", "Probar" } },
            { "btn_save", { "Save", "Enregistrer", "Speichern", "Salva", "Guardar" } },
            { "btn_refresh_relay", { "Refresh", "Actualiser", "Aktualisieren", "Aggiorna", "Actualizar" } },
            { "btn_sign_in", { "Sign in with GitHub…", "Se connecter avec GitHub…", "Mit GitHub anmelden…",
                "Accedi con GitHub…", "Iniciar sesión con GitHub…" } },
            { "btn_cancel_sign_in", { "Cancel the sign-in", "Annuler la connexion", "Anmeldung abbrechen",
                "Annulla l'accesso", "Cancelar el inicio de sesión" } },
            { "btn_sign_out", { "Sign out", "Se déconnecter", "Abmelden", "Esci", "Cerrar sesión" } },
            { "relay_testing", { "The engine is being asked…", "Le moteur est interrogé…", "Die Engine wird abgefragt…",
                "Il motore viene interrogato…", "Se consulta el motor…" } },
            { "relay_test_ok", { "The engine answers: {n} models.", "Le moteur répond : {n} modèles.",
                "Die Engine antwortet: {n} Modelle.", "Il motore risponde: {n} modelli.",
                "El motor responde: {n} modelos." } },
            { "relay_test_failed", { "The test failed: {e}", "Le test a échoué : {e}",
                "Der Test ist fehlgeschlagen: {e}",
                "La prova non è riuscita: {e}", "La prueba falló: {e}" } },
            { "relay_test_base", { "The interface answers at {u}.", "L'interface répond à {u}.",
                "Die Schnittstelle antwortet unter {u}.", "L'interfaccia risponde a {u}.",
                "La interfaz responde en {u}." } },
            { "relay_model_unlisted", { "{m} is not among its models.", "{m} ne figure pas parmi ses modèles.",
                "{m} ist nicht unter seinen Modellen.", "{m} non è tra i suoi modelli.",
                "{m} no figura entre sus modelos." } },
            { "relay_engine_says", { "The engine says: {d}", "Le moteur indique : {d}", "Die Engine meldet: {d}",
                "Il motore indica: {d}", "El motor indica: {d}" } },
            { "relay_saved", { "The relay is saved.", "Le relais est enregistré.", "Das Relais ist gespeichert.",
                "L'inoltro è salvato.", "El relé está guardado." } },
            { "col_model", { "Model", "Modèle", "Modell", "Modello", "Modelo" } },
            // The company or the organisation that produced a model.
            { "col_publisher", { "Developer", "Producteur", "Hersteller", "Produttore", "Productor" } },
            { "col_roles", { "Functions", "Fonctions", "Funktionen", "Funzioni", "Funciones" } },
            { "col_size", { "Size", "Taille", "Größe", "Dimensione", "Tamaño" } },
            { "col_state", { "State", "État", "Status", "Stato", "Estado" } },
            { "col_active", { "Active for", "Actif pour", "Aktiv für", "Attivo per", "Activo para" } },
            { "col_inputs", { "Inputs", "Entrées", "Eingaben", "Ingressi", "Entradas" } },
            { "input_text", { "Text", "Texte", "Text", "Testo", "Texto" } },
            { "input_image", { "Image", "Image", "Bild", "Immagine", "Imagen" } },
            { "input_audio", { "Sound", "Son", "Ton", "Audio", "Sonido" } },
            { "state_builtin", { "Comes with Albireo", "Livré avec Albireo", "Mit Albireo geliefert",
                "Fornito con Albireo", "Incluido con Albireo" } },
            { "lbl_inputs", { "Inputs", "Entrées", "Eingaben", "Ingressi", "Entradas" } },
            { "lbl_publisher", { "Developer", "Producteur", "Hersteller", "Produttore", "Productor" } },
            { "role_general", { "General", "Général", "Allgemein", "Generale", "General" } },
            { "role_code", { "Code", "Code", "Code", "Codice", "Código" } },
            { "role_embedding", { "Document search", "Recherche documentaire", "Dokumentensuche",
                "Ricerca nei documenti", "Búsqueda en documentos" } },
            { "role_security", { "Cybersecurity", "Cybersécurité", "Cybersicherheit", "Cybersicurezza",
                "Ciberseguridad" } },
            { "role_background", { "Background work", "Tâches de fond", "Hintergrundaufgaben",
                "Attività in background", "Tareas en segundo plano" } },
            { "roles_all", { "All functions", "Toutes les fonctions", "Alle Funktionen", "Tutte le funzioni",
                "Todas las funciones" } },
            { "state_installed", { "Installed", "Installé", "Installiert", "Installato", "Instalado" } },
            { "state_available", { "Available", "Disponible", "Verfügbar", "Disponibile", "Disponible" } },
            { "state_downloading", { "Downloading {p} %", "Téléchargement {p} %", "Download {p} %", "Download {p} %",
                "Descargando {p} %" } },
            { "state_verifying", { "Checking", "Vérification", "Prüfung", "Verifica", "Comprobando" } },
            { "state_queued", { "Waiting", "En attente", "Wartet", "In attesa", "En espera" } },
            { "state_error", { "Error", "Erreur", "Fehler", "Errore", "Error" } },
            { "state_unloading", { "Unloading", "Déchargement", "Wird entladen", "Rilascio in corso",
                "Liberando memoria" } },
            { "state_removing", { "Deleting", "Suppression", "Wird gelöscht", "Eliminazione", "Eliminando" } },
            // The errors of the service, by their code ({m}: the model).
            { "err_stopping", { "The service is stopping.", "Le service s'arrête.", "Der Dienst wird beendet.",
                "Il servizio si sta arrestando.", "El servicio se está deteniendo." } },
            { "err_offline", { "Offline mode: the catalog, the models and the updates come from imports.",
                "Mode hors ligne : le catalogue, les modèles et les mises à jour viennent d'imports.",
                "Offline-Modus: Katalog, Modelle und Updates kommen aus Importen.",
                "Modalità offline: il catalogo, i modelli e gli aggiornamenti provengono da importazioni.",
                "Modo sin conexión: el catálogo, los modelos y las actualizaciones proceden de importaciones." } },
            { "err_service", { "The Albireo service does not answer ({e}).", "Le service Albireo ne répond pas ({e}).",
                "Der Albireo-Dienst antwortet nicht ({e}).", "Il servizio Albireo non risponde ({e}).",
                "El servicio Albireo no responde ({e})." } },
            { "err_port_unavailable", { "The port {port} is in use or cannot be opened: choose another one.",
                "Le port {port} est utilisé ou ne peut pas être ouvert : choisissez-en un autre.",
                "Der Port {port} wird verwendet oder kann nicht geöffnet werden: Wählen Sie einen anderen.",
                "La porta {port} è in uso o non può essere aperta: sceglietene un'altra.",
                "El puerto {port} está en uso o no se puede abrir: elija otro." } },
            { "err_relay_secret", { "The masked key of the relay applies to its saved provider, address and user only: "
                "type the key again.",
                "La clé masquée du relais ne vaut que pour son fournisseur, son adresse et son utilisateur "
                "enregistrés : saisissez la clé à nouveau.",
                "Der verdeckte Schlüssel des Relais gilt nur für seinen gespeicherten Anbieter, seine Adresse und "
                "seinen Benutzer: Geben Sie den Schlüssel erneut ein.",
                "La chiave nascosta dell'inoltro vale solo per il fornitore, l'indirizzo e l'utente salvati: "
                "digitate di nuovo la chiave.",
                "La clave oculta del relé solo vale para su proveedor, dirección y usuario guardados: escriba la "
                "clave de nuevo." } },
            { "err_relay_address", { "The address is not valid: http:// or https:// followed by the base of the "
                "interface.", "L'adresse n'est pas valide : http:// ou https:// suivi de la base de l'interface.",
                "Die Adresse ist ungültig: http:// oder https://, gefolgt von der Basis der Schnittstelle.",
                "L'indirizzo non è valido: http:// o https:// seguito dalla base dell'interfaccia.",
                "La dirección no es válida: http:// o https:// seguido de la base de la interfaz." } },
            { "err_relay_key_missing", { "The key is missing.", "La clé manque.", "Der Schlüssel fehlt.",
                "Manca la chiave.", "Falta la clave." } },
            { "err_relay_password_missing", { "The password is missing.", "Le mot de passe manque.",
                "Das Passwort fehlt.", "Manca la password.", "Falta la contraseña." } },
            { "err_relay_offline", { "Offline mode: this provider needs the Internet.",
                "Mode hors ligne : ce fournisseur demande l'accès à Internet.",
                "Offlinemodus: Dieser Anbieter benötigt das Internet.",
                "Modalità offline: questo fornitore richiede Internet.",
                "Modo sin conexión: este proveedor necesita Internet." } },
            { "err_relay_offline_remote", { "Offline mode: the address of the engine is neither on this computer nor "
                "on the local network.", "Mode hors ligne : l'adresse du moteur n'est ni sur cet ordinateur ni sur le "
                "réseau local.", "Offlinemodus: Die Adresse der Engine liegt weder auf diesem Computer noch im lokalen "
                "Netzwerk.", "Modalità offline: l'indirizzo del motore non è né su questo computer né sulla rete "
                "locale.",
                "Modo sin conexión: la dirección del motor no está ni en este equipo ni en la red local." } },
            { "err_relay_offline_unresolved", { "Offline mode: the name of the engine is not resolved on this "
                "network.",
                "Mode hors ligne : le nom du moteur n'est pas résolu sur ce réseau.",
                "Offlinemodus: Der Name der Engine wird in diesem Netzwerk nicht aufgelöst.",
                "Modalità offline: il nome del motore non viene risolto su questa rete.",
                "Modo sin conexión: el nombre del motor no se resuelve en esta red." } },
            { "err_relay_unreachable", { "The external engine cannot be reached.", "Le moteur externe est injoignable.",
                "Die externe Engine ist nicht erreichbar.", "Il motore esterno non è raggiungibile.",
                "No se puede contactar con el motor externo." } },
            { "err_relay_proxy", { "The proxy of the settings cannot be reached.", "Le proxy des paramètres est "
                "injoignable.", "Der Proxy der Einstellungen ist nicht erreichbar.",
                "Il proxy delle impostazioni non è raggiungibile.",
                "No se puede contactar con el proxy de la configuración." } },
            { "err_relay_certificate", { "The certificate of the external engine is not trusted, or names another "
                "server.", "Le certificat du moteur externe n'est pas reconnu, ou nomme un autre serveur.",
                "Das Zertifikat der externen Engine wird nicht anerkannt oder nennt einen anderen Server.",
                "Il certificato del motore esterno non è riconosciuto, o indica un altro server.",
                "El certificado del motor externo no es de confianza o nombra otro servidor." } },
            { "err_relay_no_answer", { "The external engine stopped answering.", "Le moteur externe ne répond plus.",
                "Die externe Engine antwortet nicht mehr.", "Il motore esterno non risponde più.",
                "El motor externo dejó de responder." } },
            { "err_copilot_token_refused", { "GitHub Copilot refuses the token of the account: it was revoked on "
                "GitHub, unused for a year, or replaced by newer sign-ins of the account. Sign in again.",
                "GitHub Copilot refuse le jeton du compte : il a été révoqué sur GitHub, est resté inutilisé un an, "
                "ou a été remplacé par des connexions plus récentes du compte. Reconnectez-vous.",
                "GitHub Copilot lehnt das Token des Kontos ab: Es wurde auf GitHub widerrufen, ein Jahr lang nicht "
                "verwendet oder durch neuere Anmeldungen des Kontos ersetzt. Melden Sie sich erneut an.",
                "GitHub Copilot rifiuta il token dell'account: è stato revocato su GitHub, è rimasto inutilizzato "
                "per un anno o è stato sostituito da accessi più recenti dell'account. Accedi di nuovo.",
                "GitHub Copilot rechaza el token de la cuenta: se revocó en GitHub, no se usó durante un año o lo "
                "sustituyeron inicios de sesión más recientes de la cuenta. Vuelva a iniciar sesión." } },
            { "err_relay_http_key", { "The external engine refuses the key or the user (HTTP {s}).",
                "Le moteur externe refuse la clé ou l'utilisateur (HTTP {s}).",
                "Die externe Engine lehnt den Schlüssel oder den Benutzer ab (HTTP {s}).",
                "Il motore esterno rifiuta la chiave o l'utente (HTTP {s}).",
                "El motor externo rechaza la clave o el usuario (HTTP {s})." } },
            { "err_relay_http_credit", { "The account of the external engine has no credit left (HTTP {s}).",
                "Le compte du moteur externe n'a plus de crédit (HTTP {s}).",
                "Das Konto der externen Engine hat kein Guthaben mehr (HTTP {s}).",
                "L'account del motore esterno non ha più credito (HTTP {s}).",
                "La cuenta del motor externo no tiene saldo (HTTP {s})." } },
            { "err_relay_http_address", { "The external engine knows neither this model nor this address (HTTP {s}).",
                "Le moteur externe ne connaît ni ce modèle ni cette adresse (HTTP {s}).",
                "Die externe Engine kennt weder dieses Modell noch diese Adresse (HTTP {s}).",
                "Il motore esterno non conosce né questo modello né questo indirizzo (HTTP {s}).",
                "El motor externo no conoce ni este modelo ni esta dirección (HTTP {s})." } },
            { "err_relay_http_size", { "The external engine refuses a request this large (HTTP {s}).",
                "Le moteur externe refuse une requête aussi grande (HTTP {s}).",
                "Die externe Engine lehnt eine so große Anfrage ab (HTTP {s}).",
                "Il motore esterno rifiuta una richiesta così grande (HTTP {s}).",
                "El motor externo rechaza una solicitud tan grande (HTTP {s})." } },
            { "err_relay_http_limit", { "The external engine limits the requests or the credits of the account "
                "(HTTP {s}).", "Le moteur externe limite les requêtes ou les crédits du compte (HTTP {s}).",
                "Die externe Engine begrenzt die Anfragen oder das Guthaben des Kontos (HTTP {s}).",
                "Il motore esterno limita le richieste o i crediti dell'account (HTTP {s}).",
                "El motor externo limita las solicitudes o el saldo de la cuenta (HTTP {s})." } },
            { "err_relay_http_failing", { "The external engine is overloaded or failing (HTTP {s}).",
                "Le moteur externe est surchargé ou en panne (HTTP {s}).",
                "Die externe Engine ist überlastet oder gestört (HTTP {s}).",
                "Il motore esterno è sovraccarico o guasto (HTTP {s}).",
                "El motor externo está sobrecargado o falla (HTTP {s})." } },
            { "err_relay_http_refused", { "The external engine refuses the request (HTTP {s}).",
                "Le moteur externe refuse la requête (HTTP {s}).",
                "Die externe Engine lehnt die Anfrage ab (HTTP {s}).",
                "Il motore esterno rifiuta la richiesta (HTTP {s}).",
                "El motor externo rechaza la solicitud (HTTP {s})." } },
            { "err_relay_not_interface", { "The address answers without the list of models of an interface of "
                "OpenAI.", "L'adresse répond sans la liste de modèles d'une interface OpenAI.",
                "Die Adresse antwortet ohne die Modellliste einer OpenAI-Schnittstelle.",
                "L'indirizzo risponde senza l'elenco dei modelli di un'interfaccia OpenAI.",
                "La dirección responde sin la lista de modelos de una interfaz de OpenAI." } },
            { "err_foundry_address", { "The address is not valid: https:// followed by the endpoint of the resource.",
                "L'adresse n'est pas valide : https:// suivi du point de terminaison de la ressource.",
                "Die Adresse ist ungültig: https://, gefolgt vom Endpunkt der Ressource.",
                "L'indirizzo non è valido: https:// seguito dall'endpoint della risorsa.",
                "La dirección no es válida: https:// seguido del punto de conexión del recurso." } },
            { "err_foundry_not_resource", { "The address answers without the list of the models deployed on a "
                "Foundry resource.", "L'adresse répond sans la liste des modèles déployés d'une ressource Foundry.",
                "Die Adresse antwortet ohne die Liste der Modelle, die auf einer Foundry-Ressource bereitgestellt "
                "sind.", "L'indirizzo risponde senza l'elenco dei modelli distribuiti su una risorsa Foundry.",
                "La dirección responde sin la lista de los modelos implementados en un recurso de Foundry." } },
            { "err_copilot_no_application", { "No GitHub application is given for the sign-in: type the client ID of "
                "an OAuth application of GitHub whose device flow is turned on, or a token.",
                "Aucune application GitHub n'est indiquée pour la connexion : saisissez le client ID d'une application "
                "OAuth de GitHub dont le flux d'appareil est activé, ou un jeton.",
                "Für die Anmeldung ist keine GitHub-Anwendung angegeben: Geben Sie die Client-ID einer "
                "OAuth-Anwendung von GitHub mit aktiviertem Gerätefluss oder ein Token ein.",
                "Nessuna applicazione GitHub è indicata per l'accesso: inserite il client ID di un'applicazione OAuth "
                "di GitHub con il flusso dispositivo attivo, oppure un token.",
                "No se indica ninguna aplicación de GitHub para iniciar sesión: escriba el client ID de una "
                "aplicación OAuth de GitHub con el flujo de dispositivo activado, o un token." } },
            { "err_copilot_device_flow", { "The device flow of the GitHub application is turned off: turn on Enable "
                "Device Flow in its settings on GitHub.",
                "Le flux d'appareil de l'application GitHub est désactivé : cochez Enable Device Flow dans ses "
                "réglages sur GitHub.",
                "Der Gerätefluss der GitHub-Anwendung ist deaktiviert: Aktivieren Sie Enable Device Flow in ihren "
                "Einstellungen auf GitHub.",
                "Il flusso dispositivo dell'applicazione GitHub è disattivato: attivate Enable Device Flow nelle sue "
                "impostazioni su GitHub.",
                "El flujo de dispositivo de la aplicación de GitHub está desactivado: active Enable Device Flow en su "
                "configuración en GitHub." } },
            { "err_copilot_application", { "GitHub does not know this application: check its client ID.",
                "GitHub ne connaît pas cette application : vérifiez son client ID.",
                "GitHub kennt diese Anwendung nicht: Prüfen Sie ihre Client-ID.",
                "GitHub non conosce questa applicazione: verificate il suo client ID.",
                "GitHub no conoce esta aplicación: compruebe su client ID." } },
            { "err_copilot_sign_in_refused", { "GitHub refused the sign-in.", "GitHub a refusé la connexion.",
                "GitHub hat die Anmeldung abgelehnt.", "GitHub ha rifiutato l'accesso.",
                "GitHub rechazó el inicio de sesión." } },
            { "err_copilot_expired", { "The code expired before it was typed on GitHub: sign in again.",
                "Le code a expiré avant sa saisie sur GitHub : reconnectez-vous.",
                "Der Code ist abgelaufen, bevor er bei GitHub eingegeben wurde: Melden Sie sich erneut an.",
                "Il codice è scaduto prima di essere digitato su GitHub: accedete di nuovo.",
                "El código caducó antes de escribirse en GitHub: vuelva a iniciar sesión." } },
            { "err_copilot_denied", { "The access was refused on GitHub.", "L'accès a été refusé sur GitHub.",
                "Der Zugriff wurde bei GitHub abgelehnt.", "L'accesso è stato rifiutato su GitHub.",
                "El acceso se rechazó en GitHub." } },
            { "err_copilot_store", { "The settings could not keep the token.",
                "Les réglages n'ont pas pu conserver le jeton.", "Die Einstellungen konnten das Token nicht speichern.",
                "Le impostazioni non hanno potuto conservare il token.",
                "La configuración no pudo guardar el token." } },
            { "err_copilot_sign_in_failed", { "The sign-in failed.", "La connexion a échoué.",
                "Die Anmeldung ist fehlgeschlagen.", "L'accesso non è riuscito.", "El inicio de sesión falló." } },
            { "err_copilot_signed_out", { "GitHub Copilot is not signed in: sign in with GitHub or type a token.",
                "GitHub Copilot n'est pas connecté : connectez-vous avec GitHub ou saisissez un jeton.",
                "GitHub Copilot ist nicht angemeldet: Melden Sie sich mit GitHub an oder geben Sie ein Token ein.",
                "GitHub Copilot non è connesso: accedete con GitHub o inserite un token.",
                "GitHub Copilot no tiene sesión iniciada: inicie sesión con GitHub o escriba un token." } },
            { "err_copilot_no_model", { "The GitHub Copilot account lists no chat model.",
                "Le compte GitHub Copilot ne propose aucun modèle de discussion.",
                "Das GitHub-Copilot-Konto bietet kein Chatmodell an.",
                "L'account GitHub Copilot non offre alcun modello di chat.",
                "La cuenta de GitHub Copilot no ofrece ningún modelo de chat." } },
            { "err_proxy_password", { "The masked password of the proxy applies to its saved address and user only: "
                "type the password again.", "Le mot de passe masqué du proxy ne vaut que pour l'adresse et "
                "l'utilisateur enregistrés : saisissez à nouveau le mot de passe.", "Das maskierte Kennwort des "
                "Proxys gilt nur für die gespeicherte Adresse und den gespeicherten Benutzer: Geben Sie das Kennwort "
                "erneut ein.", "La password mascherata del proxy vale solo per l'indirizzo e l'utente salvati: "
                "digitate di nuovo la password.", "La contraseña oculta del proxy solo sirve para la dirección y el "
                "usuario guardados: escriba de nuevo la contraseña." } },
            { "err_not_in_catalog", { "{m} is not in the catalog.", "{m} ne figure pas dans le catalogue.",
                "{m} ist nicht im Katalog.", "{m} non è nel catalogo.", "{m} no está en el catálogo." } },
            { "err_catalog_entry", { "The catalog entry of {m} is not valid; update the catalog.",
                "L'entrée du catalogue pour {m} n'est pas valide ; actualisez le catalogue.",
                "Der Katalogeintrag von {m} ist ungültig; aktualisieren Sie den Katalog.",
                "La voce del catalogo di {m} non è valida; aggiornate il catalogo.",
                "La entrada del catálogo de {m} no es válida; actualice el catálogo." } },
            { "err_disk_space", { "Not enough space in the models folder for {m}: {needed} are needed, {model} for "
                "the model and {reserve} kept free for the system, and {available} are free. Free some space, or "
                "choose a models folder on another drive in This computer.",
                "Espace insuffisant dans le dossier des modèles pour {m} : il faut {needed}, soit {model} pour le "
                "modèle et {reserve} laissés libres pour le système, et {available} sont libres. Libérez de la "
                "place, ou choisissez un dossier des modèles sur un autre disque dans Cet ordinateur.",
                "Nicht genug Platz im Modellordner für {m}: Benötigt werden {needed}, {model} für das Modell und "
                "{reserve}, die für das System frei bleiben, und {available} sind frei. Geben Sie Speicherplatz "
                "frei oder wählen Sie unter Dieser Computer einen Modellordner auf einem anderen Laufwerk.",
                "Spazio insufficiente nella cartella dei modelli per {m}: servono {needed}, {model} per il modello "
                "e {reserve} lasciati liberi per il sistema, e sono liberi {available}. Liberate spazio o scegliete "
                "una cartella dei modelli su un altro disco in Questo computer.",
                "No hay espacio suficiente en la carpeta de modelos para {m}: se necesitan {needed}, {model} para "
                "el modelo y {reserve} que quedan libres para el sistema, y hay {available} libres. Libere espacio "
                "o elija una carpeta de modelos en otra unidad en Este equipo." } },
            { "err_unknown_role", { "Unknown function: {role}.", "Fonction inconnue : {role}.",
                "Unbekannte Funktion: {role}.", "Funzione sconosciuta: {role}.", "Función desconocida: {role}." } },
            { "err_role_not_served", { "{m} does not answer for this function any more: the list shows its "
                "functions as they are now.", "{m} ne répond plus pour cette fonction : la liste montre ses "
                "fonctions telles qu'elles sont à présent.", "{m} antwortet nicht mehr für diese Funktion: Die Liste "
                "zeigt seine Funktionen, wie sie jetzt sind.", "{m} non risponde più per questa funzione: l'elenco "
                "mostra le sue funzioni come sono ora.", "{m} ya no responde para esta función: la lista muestra "
                "sus funciones tal como son ahora." } },
            { "err_not_installed", { "{m} is not installed.", "{m} n'est pas installé.", "{m} ist nicht installiert.",
                "{m} non è installato.", "{m} no está instalado." } },
            { "err_being_deleted", { "{m} is being deleted, once its requests in progress are served.",
                "{m} est en cours de suppression, une fois servies ses requêtes en cours.",
                "{m} wird gelöscht, sobald seine laufenden Anfragen beantwortet sind.",
                "{m} è in corso di eliminazione, appena servite le sue richieste in corso.",
                "{m} se está eliminando, en cuanto se atiendan sus solicitudes en curso." } },
            { "err_needs_embedding_model", { "{m} writes text: the document search needs an embedding model.",
                "{m} rédige du texte : la recherche documentaire demande un modèle d'embeddings.",
                "{m} schreibt Text: Die Dokumentensuche braucht ein Embedding-Modell.",
                "{m} scrive testo: la ricerca nei documenti richiede un modello di embedding.",
                "{m} escribe texto: la búsqueda en documentos necesita un modelo de embeddings." } },
            { "err_embedding_model_only", { "{m} computes the vectors of the document search and answers no "
                "conversation.", "{m} calcule les vecteurs de la recherche documentaire et ne répond à aucune "
                "conversation.", "{m} berechnet die Vektoren der Dokumentensuche und beantwortet keine Unterhaltung.",
                "{m} calcola i vettori della ricerca nei documenti e non risponde ad alcuna conversazione.",
                "{m} calcula los vectores de la búsqueda en documentos y no responde a ninguna conversación." } },
            { "err_load_failed", { "{m} could not be loaded: {e}", "{m} n'a pas pu être chargé : {e}",
                "{m} konnte nicht geladen werden: {e}", "{m} non è stato caricato: {e}",
                "{m} no se pudo cargar: {e}" } },
            { "err_embedding_needed", { "The document search needs an embedding model: activate another one for this "
                "function to replace {m}.", "La recherche documentaire a besoin d'un modèle d'embeddings : activez-en "
                "un autre pour cette fonction afin de remplacer {m}.", "Die Dokumentensuche braucht ein "
                "Embedding-Modell: Aktivieren Sie ein anderes für diese Funktion, um {m} zu ersetzen.",
                "La ricerca nei documenti ha bisogno di un modello di embedding: attivatene un altro per questa "
                "funzione per sostituire {m}.", "La búsqueda en documentos necesita un modelo de embeddings: active "
                "otro para esta función para sustituir a {m}." } },
            { "err_builtin_model", { "{m} comes with Albireo: it can leave its functions to other models, it "
                "cannot be deleted.", "{m} est livré avec Albireo : il peut laisser ses fonctions à d'autres modèles, "
                "il ne peut pas être supprimé.", "{m} wird mit Albireo ausgeliefert: Es kann seine Funktionen anderen "
                "Modellen überlassen, aber nicht gelöscht werden.", "{m} è fornito con Albireo: può lasciare le sue "
                "funzioni ad altri modelli, non può essere eliminato.", "{m} se incluye con Albireo: puede dejar sus "
                "funciones a otros modelos, no se puede eliminar." } },
            { "err_builtin_installed", { "{m} comes with Albireo and is installed already.",
                "{m} est livré avec Albireo et déjà installé.",
                "{m} wird mit Albireo ausgeliefert und ist bereits installiert.",
                "{m} è fornito con Albireo ed è già installato.", "{m} se incluye con Albireo y ya está instalado." } },
            { "err_delete_failed", { "{m} could not be deleted: its file is in use or protected ({file}).",
                "{m} n'a pas pu être supprimé : son fichier est utilisé ou protégé ({file}).",
                "{m} konnte nicht gelöscht werden: Seine Datei ist in Gebrauch oder geschützt ({file}).",
                "{m} non è stato eliminato: il suo file è in uso o protetto ({file}).",
                "{m} no se pudo eliminar: su archivo está en uso o protegido ({file})." } },
            { "err_download_failed", { "The download failed: {e}", "Le téléchargement a échoué : {e}",
                "Der Download ist fehlgeschlagen: {e}", "Il download non è riuscito: {e}",
                "La descarga ha fallado: {e}" } },
            { "err_download_unavailable", { "{m} is no longer published at its official address ({url}, status "
                "{status}). It can be downloaded again once the catalog names another address.",
                "{m} n'est plus publié à son adresse officielle ({url}, statut {status}). Son téléchargement "
                "redeviendra possible lorsque le catalogue lui donnera une autre adresse.",
                "{m} wird unter seiner offiziellen Adresse nicht mehr veröffentlicht ({url}, Status {status}). Der "
                "Download ist wieder möglich, sobald der Katalog eine andere Adresse nennt.",
                "{m} non è più pubblicato al suo indirizzo ufficiale ({url}, stato {status}). Il download tornerà "
                "possibile quando il catalogo indicherà un altro indirizzo.",
                "{m} ya no está publicado en su dirección oficial ({url}, estado {status}). La descarga volverá a ser "
                "posible cuando el catálogo indique otra dirección." } },
            { "err_download_file", { "The file of the download cannot be created: {file}",
                "Le fichier du téléchargement ne peut pas être créé : {file}",
                "Die Datei des Downloads kann nicht angelegt werden: {file}",
                "Il file del download non può essere creato: {file}",
                "No se puede crear el archivo de la descarga: {file}" } },
            { "err_download_hash", { "The downloaded file does not match the fingerprint of the catalog; it was "
                "deleted.", "Le fichier téléchargé ne correspond pas à l'empreinte du catalogue ; il a été supprimé.",
                "Die heruntergeladene Datei entspricht nicht dem Fingerabdruck des Katalogs; sie wurde gelöscht.",
                "Il file scaricato non corrisponde all'impronta del catalogo; è stato eliminato.",
                "El archivo descargado no coincide con la huella del catálogo; se ha eliminado." } },
            { "err_download_install", { "The downloaded model could not be installed: {e}",
                "Le modèle téléchargé n'a pas pu être installé : {e}",
                "Das heruntergeladene Modell konnte nicht installiert werden: {e}",
                "Il modello scaricato non è stato installato: {e}", "El modelo descargado no se pudo instalar: {e}" } },
            // The refusals of the imports by path, by their code ({path}: the path asked for).
            { "err_import_path_relative", { "The path {path} is relative: an import names a folder by its full path.",
                "Le chemin {path} est relatif : un import désigne un dossier par son chemin complet.",
                "Der Pfad {path} ist relativ: Ein Import nennt einen Ordner mit seinem vollständigen Pfad.",
                "Il percorso {path} è relativo: un'importazione indica una cartella con il suo percorso completo.",
                "La ruta {path} es relativa: una importación indica una carpeta con su ruta completa." } },
            { "err_import_path_network", { "{path} is on a network drive or share: the imports read the local drives "
                "only.", "{path} se trouve sur un lecteur ou un partage réseau : les imports ne lisent que les disques "
                "locaux.", "{path} liegt auf einem Netzlaufwerk oder einer Netzwerkfreigabe: Importe lesen nur lokale "
                "Laufwerke.", "{path} si trova su un'unità o una condivisione di rete: le importazioni leggono solo i "
                "dischi locali.", "{path} está en una unidad o un recurso compartido de red: las importaciones solo "
                "leen las unidades locales." } },
            { "err_import_path_device", { "{path} names a device or a namespace of the system: the imports read "
                "folders of the local drives only.", "{path} désigne un périphérique ou un espace de noms du "
                "système : les imports ne lisent que des dossiers des disques locaux.", "{path} bezeichnet ein Gerät "
                "oder einen Namensraum des Systems: Importe lesen nur Ordner lokaler Laufwerke.", "{path} indica un "
                "dispositivo o uno spazio dei nomi del sistema: le importazioni leggono solo cartelle dei dischi "
                "locali.", "{path} designa un dispositivo o un espacio de nombres del sistema: las importaciones solo "
                "leen carpetas de las unidades locales." } },
            { "err_import_path_invalid", { "The path {path} is not valid for an import.",
                "Le chemin {path} n'est pas valide pour un import.",
                "Der Pfad {path} ist für einen Import nicht gültig.",
                "Il percorso {path} non è valido per un'importazione.",
                "La ruta {path} no es válida para una importación." } },
            { "err_import_use_upload", { "{path} is a model file: send it with Import…, then Model files (*.gguf).",
                "{path} est un fichier de modèle : envoyez-le avec Importer…, puis Fichiers de modèle (*.gguf).",
                "{path} ist eine Modelldatei: Senden Sie sie mit Importieren… und dann Modelldateien (*.gguf).",
                "{path} è un file di modello: inviatelo con Importa…, poi File di modello (*.gguf).",
                "{path} es un archivo de modelo: envíelo con Importar… y luego Archivos de modelo (*.gguf)." } },
            { "err_import_not_found", { "{path} is not found in the import folder.",
                "{path} est introuvable dans le dossier d'import.", "{path} wurde im Importordner nicht gefunden.",
                "{path} non si trova nella cartella di importazione.",
                "{path} no se encuentra en la carpeta de importación." } },
            { "err_import_path_link", { "{path} is reached through a link, which the imports never follow.",
                "{path} est atteint par un lien, que les imports ne suivent jamais.",
                "{path} wird über eine Verknüpfung erreicht, der Importe nie folgen.",
                "{path} è raggiunto tramite un collegamento, che le importazioni non seguono mai.",
                "{path} se alcanza mediante un enlace, que las importaciones nunca siguen." } },
            { "err_import_folder_insecure", { "The import folder lets other accounts than the administrators write in "
                "it and cannot be secured: nothing is imported from it.", "Le dossier d'import permet à d'autres "
                "comptes que les administrateurs d'y écrire et ne peut pas être sécurisé : rien n'en est importé.",
                "In den Importordner können andere Konten als die Administratoren schreiben, und er lässt sich nicht "
                "absichern: Aus ihm wird nichts importiert.", "La cartella di importazione consente di scrivere ad "
                "account diversi dagli amministratori e non può essere protetta: non se ne importa nulla.", "La "
                "carpeta de importación permite escribir a cuentas distintas de los administradores y no se puede "
                "proteger: no se importa nada de ella." } },
            { "err_import_not_bundle", { "{path} is no signed offline bundle of Albireo on a local drive (catalog.json "
                "and catalog.json.sig, or feed.json and feed.json.sig). Model files are sent with Import…, then Model "
                "files (*.gguf).", "{path} n'est pas un paquet hors ligne signé d'Albireo sur un disque local "
                "(catalog.json et catalog.json.sig, ou feed.json et feed.json.sig). Les fichiers de modèle s'envoient "
                "avec Importer…, puis Fichiers de modèle (*.gguf).", "{path} ist kein signiertes Offline-Paket von "
                "Albireo auf einem lokalen Laufwerk (catalog.json und catalog.json.sig oder feed.json und "
                "feed.json.sig). Modelldateien werden mit Importieren… und dann Modelldateien (*.gguf) gesendet.",
                "{path} non è un pacchetto offline firmato di Albireo su un disco locale (catalog.json e "
                "catalog.json.sig, oppure feed.json e feed.json.sig). I file di modello si inviano con Importa…, poi "
                "File di modello (*.gguf).", "{path} no es un paquete sin conexión firmado de Albireo en una unidad "
                "local (catalog.json y catalog.json.sig, o feed.json y feed.json.sig). Los archivos de modelo se "
                "envían con Importar… y luego Archivos de modelo (*.gguf)." } },
            // The errors of the updates, by their code.
            { "err_update_check", { "The update check failed: {e}", "La recherche de mise à jour a échoué : {e}",
                "Die Update-Suche ist fehlgeschlagen: {e}", "La ricerca di aggiornamenti non è riuscita: {e}",
                "La búsqueda de actualizaciones falló: {e}" } },
            { "err_update_record", { "The update to version {version} cannot be recorded in the updates folder.",
                "La mise à jour vers la version {version} ne peut pas être enregistrée dans le dossier des mises à "
                "jour.", "Die Aktualisierung auf Version {version} kann nicht im Update-Ordner gespeichert werden.",
                "L'aggiornamento alla versione {version} non può essere registrato nella cartella degli "
                "aggiornamenti.", "La actualización a la versión {version} no se puede registrar en la carpeta de "
                "actualizaciones." } },
            { "err_update_feed_missing", { "No signed update feed lies beside the installer of version {version}.",
                "Aucun flux de mise à jour signé n'accompagne le programme d'installation de la version {version}.",
                "Neben dem Installationsprogramm der Version {version} liegt kein signierter Update-Feed.",
                "Accanto al programma di installazione della versione {version} non c'è alcun feed di aggiornamento "
                "firmato.", "Junto al programa de instalación de la versión {version} no hay ningún canal de "
                "actualización firmado." } },
            { "err_update_feed_missing_folder", { "{folder} holds no signed update feed (feed.json and feed.json.sig).",
                "{folder} ne contient aucun flux de mise à jour signé (feed.json et feed.json.sig).",
                "{folder} enthält keinen signierten Update-Feed (feed.json und feed.json.sig).",
                "{folder} non contiene alcun feed di aggiornamento firmato (feed.json e feed.json.sig).",
                "{folder} no contiene ningún canal de actualización firmado (feed.json y feed.json.sig)." } },
            { "err_update_signature", { "The signature of {file} is not valid.",
                "La signature de {file} n'est pas valide.", "Die Signatur von {file} ist ungültig.",
                "La firma di {file} non è valida.", "La firma de {file} no es válida." } },
            { "err_update_feed_mismatch", { "{file} does not describe the installer of version {version}.",
                "{file} ne décrit pas le programme d'installation de la version {version}.",
                "{file} beschreibt nicht das Installationsprogramm der Version {version}.",
                "{file} non descrive il programma di installazione della versione {version}.",
                "{file} no describe el programa de instalación de la versión {version}." } },
            { "err_update_outside", { "The installer of the update {file} lies outside the updates folder.",
                "Le programme d'installation de la mise à jour {file} se trouve hors du dossier des mises à jour.",
                "Das Installationsprogramm der Aktualisierung {file} liegt außerhalb des Update-Ordners.",
                "Il programma di installazione dell'aggiornamento {file} si trova fuori dalla cartella degli "
                "aggiornamenti.", "El programa de instalación de la actualización {file} está fuera de la carpeta de "
                "actualizaciones." } },
            { "err_update_installer_mismatch", { "The installer of version {version} does not match its signed feed.",
                "Le programme d'installation de la version {version} ne correspond pas à son flux signé.",
                "Das Installationsprogramm der Version {version} entspricht nicht seinem signierten Feed.",
                "Il programma di installazione della versione {version} non corrisponde al suo feed firmato.",
                "El programa de instalación de la versión {version} no coincide con su canal firmado." } },
            { "err_update_feed_invalid", { "The update feed is incomplete or names no version.",
                "Le flux des mises à jour est incomplet ou n'indique aucune version.",
                "Der Update-Feed ist unvollständig oder nennt keine Version.",
                "Il feed degli aggiornamenti è incompleto o non indica alcuna versione.",
                "El canal de actualizaciones está incompleto o no indica ninguna versión." } },
            { "err_update_download", { "The download of the update failed: {e}",
                "Le téléchargement de la mise à jour a échoué : {e}",
                "Der Download der Aktualisierung ist fehlgeschlagen: {e}",
                "Il download dell'aggiornamento non è riuscito: {e}", "La descarga de la actualización falló: {e}" } },
            { "err_update_not_published", { "{file} is not published yet: the update comes once this file is on "
                "the website.", "{file} n'est pas encore publié : la mise à jour viendra une fois ce fichier sur le "
                "site.", "{file} ist noch nicht veröffentlicht: Die Aktualisierung folgt, sobald die Datei auf der "
                "Website liegt.", "{file} non è ancora pubblicato: l'aggiornamento arriverà quando il file sarà sul "
                "sito.", "{file} aún no está publicado: la actualización llegará cuando el archivo esté en el sitio "
                "web." } },
            { "err_update_not_ready", { "No update is ready.", "Aucune mise à jour n'est prête.",
                "Keine Aktualisierung ist bereit.", "Nessun aggiornamento è pronto.",
                "No hay ninguna actualización lista." } },
            { "err_update_invalid", { "The version {version} of the update is not valid.",
                "La version {version} de la mise à jour n'est pas valide.",
                "Die Version {version} der Aktualisierung ist ungültig.",
                "La versione {version} dell'aggiornamento non è valida.",
                "La versión {version} de la actualización no es válida." } },
            { "err_update_start", { "The installer of the update cannot be started (error {code}).",
                "Le programme d'installation de la mise à jour ne peut pas être démarré (erreur {code}).",
                "Das Installationsprogramm der Aktualisierung kann nicht gestartet werden (Fehler {code}).",
                "Il programma di installazione dell'aggiornamento non può essere avviato (errore {code}).",
                "El programa de instalación de la actualización no se puede iniciar (error {code})." } },
            { "err_update_package_manager", { "On this system, the package manager applies the updates.",
                "Sur ce système, le gestionnaire de paquets applique les mises à jour.",
                "Auf diesem System wendet die Paketverwaltung die Aktualisierungen an.",
                "Su questo sistema, il gestore dei pacchetti applica gli aggiornamenti.",
                "En este sistema, el gestor de paquetes aplica las actualizaciones." } },
            // Why an engine cannot run on this computer, by its code.
            { "why_isa_avx2", { "the processor lacks AVX2, FMA or F16C", "le processeur ne dispose pas d'AVX2, FMA "
                "ou F16C", "dem Prozessor fehlen AVX2, FMA oder F16C", "il processore non dispone di AVX2, FMA o F16C",
                "el procesador no dispone de AVX2, FMA o F16C" } },
            { "why_isa_avx_vnni", { "the processor lacks AVX-VNNI (Intel Core from the 12th generation on, AMD Zen 5)",
                "le processeur ne dispose pas d'AVX-VNNI (Intel Core à partir de la 12e génération, AMD Zen 5)",
                "dem Prozessor fehlt AVX-VNNI (Intel Core ab der 12. Generation, AMD Zen 5)",
                "il processore non dispone di AVX-VNNI (Intel Core dalla 12ª generazione, AMD Zen 5)",
                "el procesador no dispone de AVX-VNNI (Intel Core desde la 12.ª generación, AMD Zen 5)" } },
            { "why_no_nvidia_driver", { "no NVIDIA driver is installed", "aucun pilote NVIDIA n'est installé",
                "kein NVIDIA-Treiber installiert", "nessun driver NVIDIA installato",
                "no hay ningún controlador NVIDIA instalado" } },
            { "why_old_nvidia_driver", { "the NVIDIA driver supports {driver}, this engine needs {runtime}: update "
                "the driver", "le pilote NVIDIA prend en charge {driver}, ce moteur demande {runtime} : mettez à jour "
                "le pilote", "der NVIDIA-Treiber unterstützt {driver}, diese Engine braucht {runtime}: Treiber "
                "aktualisieren", "il driver NVIDIA supporta {driver}, questo motore richiede {runtime}: aggiornate "
                "il driver", "el controlador NVIDIA admite {driver}, este motor necesita {runtime}: actualice el "
                "controlador" } },
            { "why_no_nvidia_card", { "no NVIDIA graphics card was found", "aucune carte graphique NVIDIA n'a été "
                "trouvée", "keine NVIDIA-Grafikkarte gefunden", "nessuna scheda grafica NVIDIA trovata",
                "no se ha encontrado ninguna tarjeta gráfica NVIDIA" } },
            { "why_old_nvidia_card", { "{card} predates the cards of this engine (compute capability {cc} and later)",
                "{card} est antérieure aux cartes de ce moteur (capacité de calcul {cc} et suivantes)",
                "{card} ist älter als die Karten dieser Engine (Compute Capability {cc} und höher)",
                "{card} è precedente alle schede di questo motore (capacità di calcolo {cc} e successive)",
                "{card} es anterior a las tarjetas de este motor (capacidad de cómputo {cc} y posteriores)" } },
            { "why_no_intel_device", { "no NPU or Intel graphics processor was found", "aucun NPU ni processeur "
                "graphique Intel n'a été trouvé", "keine NPU und kein Intel-Grafikprozessor gefunden",
                "nessuna NPU né processore grafico Intel trovato",
                "no se ha encontrado ninguna NPU ni procesador gráfico Intel" } },
            { "why_intel_device_unusable", { "no NPU or Intel graphics processor could be used: {detail}",
                "aucun NPU ni processeur graphique Intel n'a pu être utilisé : {detail}",
                "keine NPU und kein Intel-Grafikprozessor nutzbar: {detail}",
                "nessuna NPU né processore grafico Intel utilizzabile: {detail}",
                "no se ha podido usar ninguna NPU ni procesador gráfico Intel: {detail}" } },
            { "why_library_failed", { "the library could not be loaded (code {code})", "la bibliothèque n'a pas pu "
                "être chargée (code {code})", "die Bibliothek konnte nicht geladen werden (Code {code})",
                "la libreria non è stata caricata (codice {code})",
                "no se pudo cargar la biblioteca (código {code})" } },
            { "why_probe_timeout", { "the engine did not describe itself within {seconds} seconds",
                "le moteur ne s'est pas décrit en {seconds} secondes",
                "die Engine hat sich nicht innerhalb von {seconds} Sekunden beschrieben",
                "il motore non si è descritto entro {seconds} secondi",
                "el motor no se describió en {seconds} segundos" } },
            { "state_update", { "Update available", "Mise à jour disponible", "Update verfügbar",
                "Aggiornamento disponibile", "Actualización disponible" } },
            { "btn_download", { "Download", "Télécharger", "Herunterladen", "Scarica", "Descargar" } },
            { "btn_cancel_download", { "Cancel the download", "Annuler le téléchargement", "Download abbrechen",
                "Annulla il download", "Cancelar la descarga" } },
            { "btn_activate", { "Activate for", "Activer pour", "Aktivieren für", "Attiva per", "Activar para" } },
            { "btn_deactivate", { "Deactivate", "Désactiver", "Deaktivieren", "Disattiva", "Desactivar" } },
            { "btn_verify", { "Check the hash", "Vérifier l'empreinte", "Prüfsumme prüfen", "Verifica l'impronta",
                "Comprobar la huella" } },
            { "btn_delete", { "Delete", "Supprimer", "Löschen", "Elimina", "Eliminar" } },
            { "btn_import", { "Import…", "Importer…", "Importieren…", "Importa…", "Importar…" } },
            { "btn_refresh", { "Refresh the catalog", "Actualiser le catalogue", "Katalog aktualisieren",
                "Aggiorna il catalogo", "Actualizar el catálogo" } },
            { "import_files", { "Model files (*.gguf)", "Fichiers de modèle (*.gguf)", "Modelldateien (*.gguf)",
                "File di modello (*.gguf)", "Archivos de modelo (*.gguf)" } },
            { "import_folder_menu", { "Offline bundle or import folder…", "Paquet hors ligne ou dossier d'import…",
                "Offline-Paket oder Importordner…", "Pacchetto offline o cartella di importazione…",
                "Paquete sin conexión o carpeta de importación…" } },
            { "import_done", { "{n} models imported.", "{n} modèles importés.", "{n} Modelle importiert.",
                "{n} modelli importati.", "{n} modelos importados." } },
            { "import_already", { "{m} is installed already: it is not copied again.",
                "{m} est déjà installé : il n'est pas copié à nouveau.",
                "{m} ist bereits installiert: Es wird nicht erneut kopiert.",
                "{m} è già installato: non viene copiato di nuovo.", "{m} ya está instalado: no se copia de nuevo." } },
            { "import_already_file", { "{f} holds {m}, installed already: it is not copied again.",
                "{f} contient {m}, déjà installé : il n'est pas copié à nouveau.",
                "{f} enthält {m}, das bereits installiert ist: Es wird nicht erneut kopiert.",
                "{f} contiene {m}, già installato: non viene copiato di nuovo.",
                "{f} contiene {m}, ya instalado: no se copia de nuevo." } },
            { "import_progress", { "Importing {f}… {p} %", "Import de {f}… {p} %", "{f} wird importiert… {p} %",
                "Importazione di {f}… {p} %", "Importando {f}… {p} %" } },
            { "import_catalog", { "Catalog installed: {n} models.", "Catalogue installé : {n} modèles.",
                "Katalog installiert: {n} Modelle.", "Catalogo installato: {n} modelli.",
                "Catálogo instalado: {n} modelos." } },
            { "import_catalog_kept", { "The catalog in use was published later and stays in use.",
                "Le catalogue en service a été publié plus tard et reste en service.",
                "Der verwendete Katalog wurde später veröffentlicht und bleibt in Gebrauch.",
                "Il catalogo in uso è stato pubblicato più tardi e resta in uso.",
                "El catálogo en uso se publicó más tarde y sigue en uso." } },
            { "import_update_ready", { "Version {v} is ready: it is installed at the next restart of Albireo.",
                "La version {v} est prête : elle s'installe au prochain redémarrage d'Albireo.",
                "Version {v} ist bereit: Sie wird beim nächsten Neustart von Albireo installiert.",
                "La versione {v} è pronta: viene installata al prossimo riavvio di Albireo.",
                "La versión {v} está lista: se instala en el próximo reinicio de Albireo." } },
            { "import_update_current", { "This installation is up to date (the folder holds version {v}).",
                "Cette installation est à jour (le dossier contient la version {v}).",
                "Diese Installation ist aktuell (der Ordner enthält Version {v}).",
                "Questa installazione è aggiornata (la cartella contiene la versione {v}).",
                "Esta instalación está actualizada (la carpeta contiene la versión {v})." } },
            { "verify_ok", { "The local file matches its recorded hash.",
                "Le fichier local correspond à son empreinte enregistrée.",
                "Die lokale Datei entspricht ihrer gespeicherten Prüfsumme.",
                "Il file locale corrisponde alla sua impronta registrata.",
                "El archivo local coincide con su huella registrada." } },
            { "verify_catalog_ok", { "It matches the catalog too.", "Il correspond aussi au catalogue.",
                "Sie entspricht auch dem Katalog.", "Corrisponde anche al catalogo.",
                "También coincide con el catálogo." } },
            { "verify_catalog_bad", { "It differs from the catalog: an update is available.",
                "Il diffère du catalogue : une mise à jour est disponible.",
                "Sie weicht vom Katalog ab: Ein Update ist verfügbar.",
                "Differisce dal catalogo: è disponibile un aggiornamento.",
                "Difiere del catálogo: hay una actualización disponible." } },
            { "verify_bad", { "The local file does not match its hash. Delete it and download it again.",
                "Le fichier local ne correspond pas à son empreinte. Supprimez-le et téléchargez-le à nouveau.",
                "Die lokale Datei entspricht nicht ihrer Prüfsumme. Löschen Sie sie und laden Sie sie erneut herunter.",
                "Il file locale non corrisponde alla sua impronta. Eliminalo e scaricalo di nuovo.",
                "El archivo local no coincide con su huella. Elimínelo y descárguelo de nuevo." } },
            { "delete_confirm", { "Delete {m} from this computer?", "Supprimer {m} de cet ordinateur ?",
                "{m} von diesem Computer löschen?", "Eliminare {m} da questo computer?",
                "¿Eliminar {m} de este equipo?" } },
            { "lbl_license", { "License", "Licence", "Lizenz", "Licenza", "Licencia" } },
            { "lbl_parameters", { "Parameters", "Paramètres", "Parameter", "Parametri", "Parámetros" } },
            { "lbl_quantization", { "Quantization", "Quantification", "Quantisierung", "Quantizzazione",
                "Cuantización" } },
            { "lbl_context", { "Context", "Contexte", "Kontext", "Contesto", "Contexto" } },
            { "lbl_source", { "Source", "Source", "Quelle", "Fonte", "Fuente" } },
            { "lbl_sha256", { "SHA-256", "SHA-256", "SHA-256", "SHA-256", "SHA-256" } },
            { "lbl_free_space", { "Free space in the models folder: {s}",
                "Espace libre dans le dossier des modèles : {s}", "Freier Speicher im Modellordner: {s}",
                "Spazio libero nella cartella dei modelli: {s}", "Espacio libre en la carpeta de modelos: {s}" } },
            { "no_catalog", { "The catalog could not be fetched; the installed models are listed.",
                "Le catalogue n'a pas pu être récupéré ; les modèles installés sont listés.",
                "Der Katalog konnte nicht abgerufen werden; die installierten Modelle werden angezeigt.",
                "Non è stato possibile scaricare il catalogo; sono elencati i modelli installati.",
                "No se pudo obtener el catálogo; se muestran los modelos instalados." } },
            { "catalog_checking", { "Fetching the catalog…", "Récupération du catalogue…", "Katalog wird abgerufen…",
                "Recupero del catalogo…", "Obteniendo el catálogo…" } },
            { "catalog_error", { "The catalog could not be refreshed: {e}",
                "Le catalogue n'a pas pu être actualisé : {e}", "Der Katalog konnte nicht aktualisiert werden: {e}",
                "Non è stato possibile aggiornare il catalogo: {e}", "No se pudo actualizar el catálogo: {e}" } },
            { "catalog_offline", {
                "Offline mode: the catalog, the models and the updates come from a folder (Import…).",
                "Mode hors ligne : le catalogue, les modèles et les mises à jour viennent d'un dossier (Importer…).",
                "Offlinemodus: Katalog, Modelle und Updates kommen aus einem Ordner (Importieren…).",
                "Modalità offline: catalogo, modelli e aggiornamenti provengono da una cartella (Importa…).",
                "Modo sin conexión: el catálogo, los modelos y las actualizaciones vienen de una carpeta "
                "(Importar…)." } },

            { "host_title", { "This computer", "Cet ordinateur", "Dieser Computer", "Questo computer",
                "Este equipo" } },
            { "sec_computer", { "Computer", "Ordinateur", "Computer", "Computer", "Equipo" } },
            { "sec_engine", { "Inference engine", "Moteur d'inférence", "Inferenz-Engine", "Motore di inferenza",
                "Motor de inferencia" } },
            { "sec_memory", { "Graphics memory (V²RAM)", "Mémoire graphique (V²RAM)", "Grafikspeicher (V²RAM)",
                "Memoria grafica (V²RAM)", "Memoria gráfica (V²RAM)" } },
            { "sec_storage", { "Models folder", "Dossier des modèles", "Modellordner", "Cartella dei modelli",
                "Carpeta de modelos" } },
            { "sec_server", { "Local server", "Serveur local", "Lokaler Server", "Server locale", "Servidor local" } },
            { "sec_preferences", { "Preferences", "Préférences", "Einstellungen", "Preferenze", "Preferencias" } },
            { "lbl_name", { "Name", "Nom", "Name", "Nome", "Nombre" } },
            { "lbl_os", { "System", "Système", "System", "Sistema", "Sistema" } },
            { "lbl_cpu", { "Processor", "Processeur", "Prozessor", "Processore", "Procesador" } },
            { "lbl_cores", { "Cores / threads", "Cœurs / fils", "Kerne / Threads", "Core / thread",
                "Núcleos / hilos" } },
            { "lbl_features", { "Instructions", "Instructions", "Befehlssätze", "Istruzioni", "Instrucciones" } },
            { "lbl_memory", { "Memory", "Mémoire", "Arbeitsspeicher", "Memoria", "Memoria" } },
            { "lbl_free", { "free", "libre", "frei", "libera", "libre" } },
            { "lbl_engine", { "Engine in use", "Moteur utilisé", "Verwendete Engine", "Motore in uso",
                "Motor en uso" } },
            { "col_engine", { "Engine", "Moteur", "Engine", "Motore", "Motor" } },
            { "col_version", { "Version", "Version", "Version", "Versione", "Versión" } },
            { "col_devices", { "Devices", "Périphériques", "Geräte", "Dispositivi", "Dispositivos" } },
            { "col_measure", { "Measure", "Mesure", "Messung", "Misura", "Medida" } },
            { "usable", { "usable", "utilisable", "verwendbar", "utilizzabile", "utilizable" } },
            { "in_use", { "in use", "utilisé", "in Verwendung", "in uso", "en uso" } },
            { "unavailable", { "unavailable", "indisponible", "nicht verfügbar", "non disponibile", "no disponible" } },
            { "devices_left_out", { "devices left out: {m}", "périphériques écartés : {m}",
                "ausgelassene Geräte: {m}", "dispositivi esclusi: {m}", "dispositivos descartados: {m}" } },
            { "lbl_v2ram", { "Extend the graphics memory with the system memory and the disk (V²RAM)",
                "Étendre la mémoire graphique avec la mémoire système et le disque (V²RAM)",
                "Grafikspeicher mit Arbeitsspeicher und Datenträger erweitern (V²RAM)",
                "Estendi la memoria grafica con la memoria di sistema e il disco (V²RAM)",
                "Ampliar la memoria gráfica con la memoria del sistema y el disco (V²RAM)" } },
            { "lbl_v2ram_max", { "Maximum size (MB, 0 = automatic)", "Taille maximale (Mo, 0 = automatique)",
                "Maximale Größe (MB, 0 = automatisch)", "Dimensione massima (MB, 0 = automatica)",
                "Tamaño máximo (MB, 0 = automático)" } },
            { "v2ram_device", { "on the device", "sur le périphérique", "auf dem Gerät", "sul dispositivo",
                "en el dispositivo" } },
            { "v2ram_host", { "in system memory", "en mémoire système", "im Arbeitsspeicher",
                "nella memoria di sistema", "en la memoria del sistema" } },
            { "v2ram_disk", { "on disk", "sur disque", "auf dem Datenträger", "su disco", "en disco" } },
            { "v2ram_no_cuda", { "V²RAM extends the memory of an NVIDIA graphics card for the CUDA engine, which is "
                "not usable on this computer.", "V²RAM étend la mémoire d'une carte graphique NVIDIA pour le moteur "
                "CUDA, qui n'est pas utilisable sur cet ordinateur.", "V²RAM erweitert den Speicher einer "
                "NVIDIA-Grafikkarte für die CUDA-Engine, die auf diesem Computer nicht verwendbar ist.", "V²RAM "
                "estende la memoria di una scheda grafica NVIDIA per il motore CUDA, che non è utilizzabile su "
                "questo computer.", "V²RAM amplía la memoria de una tarjeta gráfica NVIDIA para el motor CUDA, que "
                "no se puede usar en este equipo." } },
            { "v2ram_none", { "The engine in use keeps its data in system memory.",
                "Le moteur utilisé garde ses données en mémoire système.",
                "Die verwendete Engine hält ihre Daten im Arbeitsspeicher.",
                "Il motore in uso tiene i suoi dati nella memoria di sistema.",
                "El motor en uso mantiene sus datos en la memoria del sistema." } },
            { "lbl_port", { "Port", "Port", "Port", "Porta", "Puerto" } },
            { "lbl_language", { "Language", "Langue", "Sprache", "Lingua", "Idioma" } },
            { "lbl_proxy", { "Proxy server", "Serveur proxy", "Proxyserver", "Server proxy", "Servidor proxy" } },
            { "proxy_hint", { "Empty: settings of the system; none: direct connection; or http://host:port",
                "Vide : réglages du système ; none : connexion directe ; ou http://hôte:port",
                "Leer: Einstellungen des Systems; none: direkte Verbindung; oder http://Host:Port",
                "Vuoto: impostazioni del sistema; none: connessione diretta; oppure http://host:porta",
                "Vacío: ajustes del sistema; none: conexión directa; o http://host:puerto" } },
            { "proxy_mask_hint", { "******** keeps the saved password while the address and the user stay the same.",
                "******** conserve le mot de passe enregistré tant que l'adresse et l'utilisateur restent les mêmes.",
                "******** behält das gespeicherte Kennwort, solange Adresse und Benutzer gleich bleiben.",
                "******** conserva la password salvata finché indirizzo e utente restano gli stessi.",
                "******** conserva la contraseña guardada mientras la dirección y el usuario no cambien." } },
            { "lang_auto", { "Same as Windows", "Comme Windows", "Wie Windows", "Come Windows", "Como Windows" } },
            { "lbl_auto_updates", { "Check for updates when the service starts",
                "Rechercher les mises à jour au démarrage du service", "Beim Start des Dienstes nach Updates suchen",
                "Cerca aggiornamenti all'avvio del servizio", "Buscar actualizaciones al iniciar el servicio" } },
            { "lbl_offline", { "Offline mode: this computer has no Internet access",
                "Mode hors ligne : cet ordinateur n'a pas accès à Internet",
                "Offlinemodus: Dieser Computer hat keinen Internetzugang",
                "Modalità offline: questo computer non ha accesso a Internet",
                "Modo sin conexión: este equipo no tiene acceso a Internet" } },
            { "btn_open_folder", { "Open", "Ouvrir", "Öffnen", "Apri", "Abrir" } },
            { "btn_change", { "Change…", "Modifier…", "Ändern…", "Modifica…", "Cambiar…" } },
            { "btn_apply", { "Apply", "Appliquer", "Übernehmen", "Applica", "Aplicar" } },
            { "btn_close", { "Close", "Fermer", "Schließen", "Chiudi", "Cerrar" } },
            { "restart_note", { "The service restarts to apply the change.",
                "Le service redémarre pour appliquer la modification.",
                "Der Dienst startet neu, um die Änderung zu übernehmen.",
                "Il servizio si riavvia per applicare la modifica.",
                "El servicio se reinicia para aplicar el cambio." } },
            { "saved", { "Saved.", "Enregistré.", "Gespeichert.", "Salvato.", "Guardado." } },

            { "about_title", { "About Albireo", "À propos d'Albireo", "Über Albireo", "Informazioni su Albireo",
                "Acerca de Albireo" } },
            { "about_version", { "{e}, version {v}", "{e}, version {v}", "{e}, Version {v}", "{e}, versione {v}",
                "{e}, versión {v}" } },
            { "about_built", { "Based on the open source Dlib-Transformer-extensions library",
                "Reposant sur la bibliothèque open source Dlib-Transformer-extensions",
                "Basiert auf der Open-Source-Bibliothek Dlib-Transformer-extensions",
                "Basato sulla libreria open source Dlib-Transformer-extensions",
                "Basado en la biblioteca de código abierto Dlib-Transformer-extensions" } },
            { "about_license", { "Distributed under the Boost Software License 1.0. Each model keeps its own license.",
                "Distribué sous la licence Boost Software License 1.0. Chaque modèle conserve sa propre licence.",
                "Vertrieben unter der Boost Software License 1.0. Jedes Modell behält seine eigene Lizenz.",
                "Distribuito con la Boost Software License 1.0. Ogni modello mantiene la propria licenza.",
                "Distribuido con la Boost Software License 1.0. Cada modelo conserva su propia licencia." } },
            { "btn_project", { "Project page", "Page du projet", "Projektseite", "Pagina del progetto",
                "Página del proyecto" } },

            { "setup_title", { "Albireo setup", "Installation d'Albireo", "Albireo-Installation",
                "Installazione di Albireo", "Instalación de Albireo" } },
            { "welcome_title", { "Welcome to Albireo", "Bienvenue dans Albireo", "Willkommen bei Albireo",
                "Benvenuto in Albireo", "Bienvenido a Albireo" } },
            { "welcome_text", {
                "This assistant installs Albireo Community Edition {v}: the service that runs language models on this "
                "computer, its icon in the notification area and its web application. Nothing leaves this computer.",
                "Cet assistant installe Albireo Community Edition {v} : le service qui exécute des modèles de langage "
                "sur cet ordinateur, son icône dans la zone de notification et son application web. Rien ne quitte "
                "cet ordinateur.",
                "Dieser Assistent installiert Albireo Community Edition {v}: den Dienst, der Sprachmodelle auf diesem "
                "Computer ausführt, sein Symbol im Infobereich und seine Webanwendung. Nichts verlässt diesen "
                "Computer.",
                "Questa procedura installa Albireo Community Edition {v}: il servizio che esegue i modelli linguistici "
                "su questo computer, la sua icona nell'area di notifica e la sua applicazione web. Nulla lascia "
                "questo computer.",
                "Este asistente instala Albireo Community Edition {v}: el servicio que ejecuta modelos de lenguaje en "
                "este equipo, su icono en el área de notificación y su aplicación web. Nada sale de este equipo." } },
            { "update_title", { "Albireo update", "Mise à jour d'Albireo", "Albireo-Aktualisierung",
                "Aggiornamento di Albireo", "Actualización de Albireo" } },
            { "update_text", {
                "Albireo {o} is installed in {d}. This assistant updates it to version {v} of Albireo Community "
                "Edition and keeps its settings, its models, its certificates, its shortcuts and the start of its "
                "icon.",
                "Albireo {o} est installé dans {d}. Cet assistant le met à jour vers la version {v} d'Albireo "
                "Community Edition et conserve ses réglages, ses modèles, ses certificats, ses raccourcis et le "
                "démarrage de son icône.",
                "Albireo {o} ist in {d} installiert. Dieser Assistent aktualisiert es auf Version {v} von Albireo "
                "Community Edition und behält seine Einstellungen, Modelle, Zertifikate, Verknüpfungen und den Start "
                "seines Symbols bei.",
                "Albireo {o} è installato in {d}. Questa procedura lo aggiorna alla versione {v} di Albireo Community "
                "Edition e conserva le impostazioni, i modelli, i certificati, i collegamenti e l'avvio della sua "
                "icona.",
                "Albireo {o} está instalado en {d}. Este asistente lo actualiza a la versión {v} de Albireo Community "
                "Edition y conserva sus ajustes, sus modelos, sus certificados, sus accesos directos y el inicio de "
                "su icono." } },
            { "update_newer", {
                "Albireo {o}, newer than version {v} of this assistant, is installed in {d}: it stays in place.",
                "Albireo {o}, plus récent que la version {v} de cet assistant, est installé dans {d} : il reste en "
                "place.",
                "Albireo {o}, neuer als Version {v} dieses Assistenten, ist in {d} installiert: Es bleibt erhalten.",
                "Albireo {o}, più recente della versione {v} di questa procedura, è installato in {d}: resta al suo "
                "posto.",
                "Albireo {o}, más reciente que la versión {v} de este asistente, está instalado en {d}: se "
                "mantiene." } },
            { "btn_update", { "Update", "Mettre à jour", "Aktualisieren", "Aggiorna", "Actualizar" } },
            { "update_progress", { "Update", "Mise à jour", "Aktualisierung", "Aggiornamento", "Actualización" } },
            { "update_done_title", { "Albireo is up to date", "Albireo est à jour", "Albireo ist aktuell",
                "Albireo è aggiornato", "Albireo está actualizado" } },
            { "update_done_text", { "Albireo {v} replaced version {o}. The service started again with its models.",
                "Albireo {v} a remplacé la version {o}. Le service a redémarré avec ses modèles.",
                "Albireo {v} hat Version {o} ersetzt. Der Dienst wurde mit seinen Modellen neu gestartet.",
                "Albireo {v} ha sostituito la versione {o}. Il servizio è ripartito con i suoi modelli.",
                "Albireo {v} reemplazó la versión {o}. El servicio se reinició con sus modelos." } },
            { "update_failed", { "The update failed: {e}", "La mise à jour a échoué : {e}",
                "Die Aktualisierung ist fehlgeschlagen: {e}", "L'aggiornamento non è riuscito: {e}",
                "La actualización falló: {e}" } },
            { "update_rolled_back", { "The programs of Albireo {o} were put back in place, and its service started "
                "again.", "Les programmes d'Albireo {o} ont été remis en place et son service a redémarré.",
                "Die Programme von Albireo {o} wurden wiederhergestellt, und sein Dienst wurde neu gestartet.",
                "I programmi di Albireo {o} sono stati ripristinati e il suo servizio è stato riavviato.",
                "Los programas de Albireo {o} se restablecieron y su servicio se reinició." } },
            { "install_rolled_back", { "The files copied were removed: this computer is as it was before the "
                "installation.", "Les fichiers copiés ont été supprimés : cet ordinateur est tel qu'avant "
                "l'installation.", "Die kopierten Dateien wurden entfernt: Dieser Computer ist wieder wie vor der "
                "Installation.", "I file copiati sono stati rimossi: questo computer è tornato com'era prima "
                "dell'installazione.", "Los archivos copiados se eliminaron: este equipo está como antes de la "
                "instalación." } },
            { "license_title", { "License", "Licence", "Lizenz", "Licenza", "Licencia" } },
            { "license_accept", { "I accept the terms of the license", "J'accepte les termes de la licence",
                "Ich akzeptiere die Lizenzbedingungen", "Accetto i termini della licenza",
                "Acepto los términos de la licencia" } },
            { "folder_title", { "Installation folder", "Dossier d'installation", "Installationsordner",
                "Cartella di installazione", "Carpeta de instalación" } },
            { "folder_programs", { "Programs", "Programmes", "Programme", "Programmi", "Programas" } },
            { "folder_data", { "Data: settings, logs, certificates and, by default, the models",
                "Données : réglages, journaux, certificats et, par défaut, les modèles",
                "Daten: Einstellungen, Protokolle, Zertifikate und standardmäßig die Modelle",
                "Dati: impostazioni, log, certificati e, per impostazione predefinita, i modelli",
                "Datos: ajustes, registros, certificados y, por defecto, los modelos" } },
            { "folder_models", { "Models", "Modèles", "Modelle", "Modelli", "Modelos" } },
            { "browse", { "Browse…", "Parcourir…", "Durchsuchen…", "Sfoglia…", "Examinar…" } },
            { "folder_not_fixed", { "{d} lies on a removable drive or on a network drive: choose a folder of a fixed "
                "drive of this computer.", "{d} se trouve sur un lecteur amovible ou réseau : choisissez un dossier "
                "d'un disque fixe de cet ordinateur.", "{d} liegt auf einem Wechsel- oder Netzlaufwerk: Wählen Sie "
                "einen Ordner auf einem festen Laufwerk dieses Computers.", "{d} si trova su un'unità rimovibile o di "
                "rete: scegliete una cartella di un disco fisso di questo computer.", "{d} está en una unidad "
                "extraíble o de red: elija una carpeta de un disco fijo de este equipo." } },
            { "folder_overlap", { "{d} lies in the folder of the programs, or holds it: choose a folder apart.",
                "{d} se trouve dans le dossier des programmes, ou le contient : choisissez un dossier distinct.",
                "{d} liegt im Ordner der Programme oder enthält ihn: Wählen Sie einen getrennten Ordner.",
                "{d} si trova nella cartella dei programmi, o la contiene: scegliete una cartella separata.",
                "{d} está en la carpeta de los programas, o la contiene: elija una carpeta aparte." } },
            { "folder_not_local", { "{d} is not a folder of a drive of this computer.",
                "{d} n'est pas un dossier d'un lecteur de cet ordinateur.",
                "{d} ist kein Ordner eines Laufwerks dieses Computers.",
                "{d} non è una cartella di un'unità di questo computer.",
                "{d} no es una carpeta de una unidad de este equipo." } },
            { "folder_system", { "{d} is the root of a drive, or a folder of Windows or of the users: choose a folder "
                "of its own for Albireo.", "{d} est la racine d'un lecteur, ou un dossier de Windows ou des "
                "utilisateurs : choisissez un dossier propre à Albireo.", "{d} ist das Stammverzeichnis eines "
                "Laufwerks oder ein Ordner von Windows oder der Benutzer: Wählen Sie einen eigenen Ordner für "
                "Albireo.", "{d} è la radice di un'unità, o una cartella di Windows o degli utenti: scegliete una "
                "cartella dedicata ad Albireo.", "{d} es la raíz de una unidad, o una carpeta de Windows o de los "
                "usuarios: elija una carpeta propia para Albireo." } },
            { "folder_not_empty", { "{d} already holds other files: choose a new or empty folder.",
                "{d} contient déjà d'autres fichiers : choisissez un dossier nouveau ou vide.",
                "{d} enthält bereits andere Dateien: Wählen Sie einen neuen oder leeren Ordner.",
                "{d} contiene già altri file: scegliete una cartella nuova o vuota.",
                "{d} ya contiene otros archivos: elija una carpeta nueva o vacía." } },
            { "folder_foreign", { "{d} belongs to another user, or a link made by another user leads to it: choose "
                "another folder.", "{d} appartient à un autre utilisateur, ou un lien créé par un autre utilisateur "
                "y mène : choisissez un autre dossier.", "{d} gehört einem anderen Benutzer, oder ein symbolischer "
                "Link eines anderen Benutzers führt dorthin: Wählen Sie einen anderen Ordner.", "{d} appartiene a un "
                "altro utente, oppure vi conduce un collegamento simbolico creato da un altro utente: scegliete "
                "un'altra cartella.", "{d} pertenece a otro usuario, o un enlace creado por otro usuario lleva a "
                "ella: elija otra carpeta." } },
            { "folder_parent_unsafe", { "Accounts other than the administrators may rename {p}, which holds {d}, and "
                "put a folder of their own in its place: choose a new folder at the root of a drive, which the "
                "installer creates with the permissions of Albireo, or a folder in Program Files or in ProgramData.",
                "Des comptes autres que les administrateurs peuvent renommer {p}, qui contient {d}, et mettre un "
                "dossier à eux à sa place : choisissez un nouveau dossier à la racine d'un lecteur, que "
                "l'installateur crée avec les autorisations d'Albireo, ou un dossier dans Program Files ou dans "
                "ProgramData.", "Andere Konten als die Administratoren können {p}, der {d} enthält, umbenennen und "
                "einen eigenen Ordner an seine Stelle setzen: Wählen Sie einen neuen Ordner im Stammverzeichnis "
                "eines Laufwerks, den das Installationsprogramm mit den Berechtigungen von Albireo anlegt, oder einen "
                "Ordner in Program Files oder in ProgramData.", "Account diversi dagli amministratori possono "
                "rinominare {p}, che contiene {d}, e mettere al suo posto una cartella propria: scegliete una nuova "
                "cartella nella radice di un'unità, che il programma di installazione crea con le autorizzazioni di "
                "Albireo, oppure una cartella in Program Files o in ProgramData.", "Cuentas distintas de los "
                "administradores pueden cambiar el nombre de {p}, que contiene {d}, y poner una carpeta propia en "
                "su lugar: elija una carpeta nueva en la raíz de una unidad, que el instalador crea con los permisos "
                "de Albireo, o una carpeta en Program Files o en ProgramData." } },
            { "folder_root_unsafe", { "The root of {r} lets accounts other than the administrators delete or "
                "rename the folders it holds: no folder of this drive keeps the programs or the data of Albireo "
                "safe. Choose a folder on another drive, or have an administrator take these permissions away "
                "from the root of {r}.", "La racine de {r} permet à des comptes autres que les administrateurs de "
                "supprimer ou de renommer les dossiers qu'elle contient : aucun dossier de ce lecteur ne protège "
                "les programmes ou les données d'Albireo. Choisissez un dossier sur un autre lecteur, ou faites "
                "retirer ces autorisations de la racine de {r} par un administrateur.", "Das Stammverzeichnis von "
                "{r} erlaubt anderen Konten als den Administratoren, die darin enthaltenen Ordner zu löschen oder "
                "umzubenennen: Kein Ordner dieses Laufwerks schützt die Programme oder die Daten von Albireo. "
                "Wählen Sie einen Ordner auf einem anderen Laufwerk, oder lassen Sie diese Berechtigungen von einem "
                "Administrator vom Stammverzeichnis von {r} entfernen.", "La radice di {r} consente ad account "
                "diversi dagli amministratori di eliminare o rinominare le cartelle che contiene: nessuna cartella "
                "di questa unità protegge i programmi o i dati di Albireo. Scegliete una cartella su un'altra "
                "unità, oppure fate rimuovere queste autorizzazioni dalla radice di {r} da un amministratore.", "La "
                "raíz de {r} permite a cuentas distintas de los administradores eliminar o cambiar el nombre de las "
                "carpetas que contiene: ninguna carpeta de esta unidad protege los programas o los datos de "
                "Albireo. Elija una carpeta en otra unidad, o pida a un administrador que retire estos permisos de "
                "la raíz de {r}." } },
            { "folder_drive_unavailable", { "The drive of {d} does not answer: it may be locked by BitLocker, empty "
                "or not ready yet. Unlock it or connect it, or choose another folder.", "Le lecteur de {d} ne répond "
                "pas : il peut être verrouillé par BitLocker, vide ou pas encore prêt. Déverrouillez-le ou "
                "connectez-le, ou choisissez un autre dossier.", "Das Laufwerk von {d} antwortet nicht: Es ist "
                "möglicherweise mit BitLocker gesperrt, leer oder noch nicht bereit. Entsperren oder verbinden Sie es, "
                "oder wählen Sie einen anderen Ordner.", "L'unità di {d} non risponde: può essere bloccata da "
                "BitLocker, vuota o non ancora pronta. Sbloccatela o collegatela, oppure scegliete un'altra "
                "cartella.", "La unidad de {d} no responde: puede estar bloqueada por BitLocker, vacía o aún no "
                "lista. Desbloquéela o conéctela, o elija otra carpeta." } },
            { "folder_no_permissions", { "{d} lies on a drive formatted {fs}, which keeps no permissions: Albireo "
                "lets only the administrators and its service change its programs, its data and its models. Choose "
                "a folder on a drive formatted NTFS.", "{d} se trouve sur un lecteur formaté en {fs}, qui ne "
                "conserve aucune autorisation : Albireo ne laisse que les administrateurs et son service modifier "
                "ses programmes, ses données et ses modèles. Choisissez un dossier sur un lecteur formaté en NTFS.",
                "{d} liegt auf einem mit {fs} formatierten Laufwerk, das keine Berechtigungen speichert: Albireo "
                "lässt nur die Administratoren und seinen Dienst seine Programme, Daten und Modelle ändern. Wählen "
                "Sie einen Ordner auf einem mit NTFS formatierten Laufwerk.", "{d} si trova su un'unità formattata "
                "in {fs}, che non conserva autorizzazioni: Albireo consente solo agli amministratori e al suo "
                "servizio di modificare i suoi programmi, i suoi dati e i suoi modelli. Scegliete una cartella su "
                "un'unità formattata in NTFS.", "{d} está en una unidad formateada en {fs}, que no conserva "
                "permisos: Albireo solo permite a los administradores y a su servicio modificar sus programas, sus "
                "datos y sus modelos. Elija una carpeta en una unidad formateada en NTFS." } },
            { "space_required", { "Space required by the programs: {s}", "Espace nécessaire aux programmes : {s}",
                "Speicherbedarf der Programme: {s}", "Spazio richiesto dai programmi: {s}",
                "Espacio necesario para los programas: {s}" } },
            { "space_available", { "Space available: {s}", "Espace disponible : {s}", "Verfügbarer Speicher: {s}",
                "Spazio disponibile: {s}", "Espacio disponible: {s}" } },
            { "welcome_models", { "This installer brings the models that come with Albireo ({s}): Albireo "
                "answers as soon as it is installed, without network.", "Ce programme d'installation apporte les "
                "modèles livrés avec Albireo ({s}) : Albireo répond dès son installation, sans réseau.",
                "Dieses Installationsprogramm bringt die mit Albireo gelieferten Modelle mit ({s}): Albireo "
                "antwortet gleich nach der Installation, ohne Netzwerk.", "Questo programma di installazione porta i "
                "modelli forniti con Albireo ({s}): Albireo risponde appena installato, senza rete.", "Este programa "
                "de instalación trae los modelos incluidos con Albireo ({s}): Albireo responde en cuanto se instala, "
                "sin red." } },
            { "space_models", { "A model needs 1 to 20 GB in the models folder.",
                "Un modèle occupe de 1 à 20 Go dans le dossier des modèles.",
                "Ein Modell benötigt 1 bis 20 GB im Modellordner.",
                "Un modello occupa da 1 a 20 GB nella cartella dei modelli.",
                "Un modelo ocupa de 1 a 20 GB en la carpeta de modelos." } },
            { "space_insufficient", { "Not enough free space on this drive.",
                "Espace libre insuffisant sur ce lecteur.", "Nicht genügend freier Speicher auf diesem Laufwerk.",
                "Spazio libero insufficiente su questa unità.", "No hay suficiente espacio libre en esta unidad." } },
            { "options_title", { "Options", "Options", "Optionen", "Opzioni", "Opciones" } },
            { "opt_autostart", { "Show the Albireo icon when a user signs in",
                "Afficher l'icône Albireo à l'ouverture de session", "Albireo-Symbol bei der Anmeldung anzeigen",
                "Mostra l'icona di Albireo all'accesso", "Mostrar el icono de Albireo al iniciar sesión" } },
            { "opt_desktop", { "Create a shortcut on the desktop", "Créer un raccourci sur le bureau",
                "Verknüpfung auf dem Desktop erstellen", "Crea un collegamento sul desktop",
                "Crear un acceso directo en el escritorio" } },
            { "opt_trust", { "Trust the local certificate of Albireo in the browsers",
                "Approuver le certificat local d'Albireo dans les navigateurs",
                "Dem lokalen Zertifikat von Albireo in den Browsern vertrauen",
                "Considerare attendibile nei browser il certificato locale di Albireo",
                "Confiar en el certificado local de Albireo en los navegadores" } },
            { "opt_offline", { "This computer has no Internet access (offline mode)",
                "Cet ordinateur n'a pas accès à Internet (mode hors ligne)",
                "Dieser Computer hat keinen Internetzugang (Offlinemodus)",
                "Questo computer non ha accesso a Internet (modalità offline)",
                "Este equipo no tiene acceso a Internet (modo sin conexión)" } },
            { "opt_port", { "Port of the local server", "Port du serveur local", "Port des lokalen Servers",
                "Porta del server locale", "Puerto del servidor local" } },
            { "progress_title", { "Installation", "Installation", "Installation", "Installazione", "Instalación" } },
            { "step_stop", { "Stopping the running programs", "Arrêt des programmes en cours",
                "Laufende Programme werden beendet", "Arresto dei programmi in esecuzione",
                "Deteniendo los programas en ejecución" } },
            { "step_files", { "Copying {f}", "Copie de {f}", "{f} wird kopiert", "Copia di {f}", "Copiando {f}" } },
            { "step_models", { "Installing the model {f}, which comes with Albireo",
                "Installation du modèle {f}, livré avec Albireo",
                "Das mit Albireo gelieferte Modell {f} wird installiert",
                "Installazione del modello {f}, fornito con Albireo",
                "Instalando el modelo {f}, incluido con Albireo" } },
            { "step_service", { "Registering the service", "Enregistrement du service", "Dienst wird registriert",
                "Registrazione del servizio", "Registrando el servicio" } },
            { "step_certificates", { "Creating the certificates of the local server",
                "Création des certificats du serveur local", "Zertifikate des lokalen Servers werden erstellt",
                "Creazione dei certificati del server locale", "Creando los certificados del servidor local" } },
            { "step_shortcuts", { "Creating the shortcuts", "Création des raccourcis", "Verknüpfungen werden erstellt",
                "Creazione dei collegamenti", "Creando los accesos directos" } },
            { "step_start", { "Starting the service", "Démarrage du service", "Dienst wird gestartet",
                "Avvio del servizio", "Iniciando el servicio" } },
            { "step_done", { "Done", "Terminé", "Fertig", "Completato", "Terminado" } },
            { "finish_title", { "Albireo is installed", "Albireo est installé", "Albireo ist installiert",
                "Albireo è installato", "Albireo está instalado" } },
            { "finish_text", {
                "Albireo runs as a service. Its icon in the notification area gives access to the models, to this "
                "computer's settings and to the web application.",
                "Albireo fonctionne comme un service. Son icône dans la zone de notification donne accès aux modèles, "
                "aux réglages de cet ordinateur et à l'application web.",
                "Albireo läuft als Dienst. Sein Symbol im Infobereich bietet Zugriff auf die Modelle, die "
                "Einstellungen dieses Computers und die Webanwendung.",
                "Albireo funziona come servizio. La sua icona nell'area di notifica dà accesso ai modelli, alle "
                "impostazioni di questo computer e all'applicazione web.",
                "Albireo funciona como servicio. Su icono en el área de notificación da acceso a los modelos, a los "
                "ajustes de este equipo y a la aplicación web." } },
            { "bundle_notice", { "The offline bundle next to the installer was not copied whole: {e}",
                "Le paquet hors ligne placé à côté du programme d'installation n'a pas été copié entièrement : {e}",
                "Das Offline-Paket neben dem Installationsprogramm wurde nicht vollständig kopiert: {e}",
                "Il pacchetto offline accanto al programma di installazione non è stato copiato per intero: {e}",
                "El paquete sin conexión junto al programa de instalación no se copió por completo: {e}" } },
            { "opt_launch", { "Open Albireo now", "Ouvrir Albireo maintenant", "Albireo jetzt öffnen",
                "Apri Albireo ora", "Abrir Albireo ahora" } },
            { "btn_back", { "< Back", "< Précédent", "< Zurück", "< Indietro", "< Atrás" } },
            { "btn_next", { "Next >", "Suivant >", "Weiter >", "Avanti >", "Siguiente >" } },
            { "btn_install", { "Install", "Installer", "Installieren", "Installa", "Instalar" } },
            { "btn_finish", { "Finish", "Terminer", "Fertig stellen", "Fine", "Finalizar" } },
            { "btn_cancel", { "Cancel", "Annuler", "Abbrechen", "Annulla", "Cancelar" } },
            { "btn_uninstall", { "Uninstall", "Désinstaller", "Deinstallieren", "Disinstalla", "Desinstalar" } },
            { "cancel_confirm", { "Stop the installation of Albireo?", "Interrompre l'installation d'Albireo ?",
                "Installation von Albireo abbrechen?", "Interrompere l'installazione di Albireo?",
                "¿Detener la instalación de Albireo?" } },
            { "error_title", { "Albireo setup", "Installation d'Albireo", "Albireo-Installation",
                "Installazione di Albireo", "Instalación de Albireo" } },
            { "error_failed", { "The installation failed: {e}", "L'installation a échoué : {e}",
                "Die Installation ist fehlgeschlagen: {e}", "L'installazione non è riuscita: {e}",
                "La instalación falló: {e}" } },
            { "uninstall_title", { "Uninstall Albireo", "Désinstaller Albireo", "Albireo deinstallieren",
                "Disinstalla Albireo", "Desinstalar Albireo" } },
            { "uninstall_text", { "Albireo, its service, its notification icon, its models, its settings and its "
                "logs will be removed from this computer.", "Albireo, son service, son icône de notification, ses "
                "modèles, ses réglages et ses journaux seront retirés de cet ordinateur.", "Albireo, sein Dienst, "
                "sein Infobereich-Symbol, seine Modelle, seine Einstellungen und seine Protokolle werden von diesem "
                "Computer entfernt.", "Albireo, il suo servizio, la sua icona di notifica, i suoi modelli, le sue "
                "impostazioni e i suoi log verranno rimossi da questo computer.", "Albireo, su servicio, su icono de "
                "notificación, sus modelos, sus ajustes y sus registros se eliminarán de este equipo." } },
            { "uninstall_text_keep", { "Albireo, its service and its notification icon will be removed from this "
                "computer. Its models and its settings stay for a later installation.", "Albireo, son service et son "
                "icône de notification seront retirés de cet ordinateur. Ses modèles et ses réglages restent pour une "
                "installation ultérieure.", "Albireo, sein Dienst und sein Infobereich-Symbol werden von diesem "
                "Computer entfernt. Seine Modelle und seine Einstellungen bleiben für eine spätere Installation "
                "erhalten.", "Albireo, il suo servizio e la sua icona di notifica verranno rimossi da questo "
                "computer. I suoi modelli e le sue impostazioni restano per un'installazione successiva.", "Albireo, "
                "su servicio y su icono de notificación se eliminarán de este equipo. Sus modelos y sus ajustes se "
                "conservan para una instalación posterior." } },
            { "uninstall_keep_data", { "Keep the models, the settings and the discussions for a later installation",
                "Conserver les modèles, les réglages et les discussions pour une installation ultérieure",
                "Modelle, Einstellungen und Unterhaltungen für eine spätere Installation behalten",
                "Conserva i modelli, le impostazioni e le conversazioni per un'installazione successiva",
                "Conservar los modelos, los ajustes y las conversaciones para una instalación posterior" } },
            { "uninstall_browsers", { "The discussions, projects and documents that the browsers of every account of "
                "this computer keep for Albireo are deleted too. Close the tabs and windows of Albireo in the browsers "
                "first.", "Les discussions, projets et documents que les navigateurs de chaque compte de cet "
                "ordinateur conservent pour Albireo sont également supprimés. Fermez d'abord les onglets et fenêtres "
                "d'Albireo dans les navigateurs.", "Die Unterhaltungen, Projekte und Dokumente, die die Browser aller "
                "Konten dieses Computers für Albireo speichern, werden ebenfalls gelöscht. Schließen Sie zuerst die "
                "Tabs und Fenster von Albireo in den Browsern.", "Anche le conversazioni, i progetti e i documenti che "
                "i browser di ogni account di questo computer conservano per Albireo vengono eliminati. Chiudi prima "
                "le schede e le finestre di Albireo nei browser.", "También se eliminan las conversaciones, los "
                "proyectos y los documentos que los navegadores de cada cuenta de este equipo conservan para Albireo. "
                "Cierre primero las pestañas y ventanas de Albireo en los navegadores." } },
            { "uninstall_browsers_keep", { "The browsers keep the discussions, projects and documents of Albireo: a "
                "later installation on the same port finds them again.", "Les navigateurs conservent les discussions, "
                "projets et documents d'Albireo : une installation ultérieure sur le même port les retrouve.", "Die "
                "Browser behalten die Unterhaltungen, Projekte und Dokumente von Albireo: Eine spätere Installation am "
                "selben Port findet sie wieder.", "I browser conservano le conversazioni, i progetti e i documenti di "
                "Albireo: un'installazione successiva sulla stessa porta li ritrova.", "Los navegadores conservan las "
                "conversaciones, los proyectos y los documentos de Albireo: una instalación posterior en el mismo "
                "puerto los recupera." } },
            { "step_browsers", { "Deleting the discussions kept by the browsers",
                "Suppression des discussions conservées par les navigateurs",
                "Die von den Browsern gespeicherten Unterhaltungen werden gelöscht",
                "Eliminazione delle conversazioni conservate dai browser",
                "Eliminando las conversaciones conservadas por los navegadores" } },
            { "browsers_busy", { "Albireo is still open in {b}. Close its tabs and windows there, or the browser, then "
                "choose Retry. With Cancel, its discussions stay in these browsers.", "Albireo est encore ouvert dans "
                "{b}. Fermez-y ses onglets et fenêtres, ou le navigateur, puis choisissez Réessayer. Avec Annuler, ses "
                "discussions restent dans ces navigateurs.", "Albireo ist noch geöffnet in {b}. Schließen Sie dort "
                "seine Tabs und Fenster oder den Browser und wählen Sie dann Wiederholen. Mit Abbrechen bleiben seine "
                "Unterhaltungen in diesen Browsern.", "Albireo è ancora aperto in {b}. Chiudi lì le sue schede e "
                "finestre, o il browser, poi scegli Riprova. Con Annulla, le sue conversazioni restano in questi "
                "browser.", "Albireo sigue abierto en {b}. Cierre allí sus pestañas y ventanas, o el navegador, y "
                "elija Reintentar. Con Cancelar, sus conversaciones se quedan en estos navegadores." } },
            { "uninstall_browsers_kept", { "The discussions of Albireo stay in {b}. To delete them, remove the data of "
                "the site localhost in the settings of these browsers.", "Les discussions d'Albireo restent dans {b}. "
                "Pour les supprimer, effacez les données du site localhost dans les paramètres de ces navigateurs.",
                "Die Unterhaltungen von Albireo bleiben in {b}. Um sie zu löschen, entfernen Sie die Daten der Website "
                "localhost in den Einstellungen dieser Browser.", "Le conversazioni di Albireo restano in {b}. Per "
                "eliminarle, cancella i dati del sito localhost nelle impostazioni di questi browser.", "Las "
                "conversaciones de Albireo se quedan en {b}. Para eliminarlas, borre los datos del sitio localhost en "
                "la configuración de estos navegadores." } },
            { "uninstall_done", { "Albireo was removed from this computer.", "Albireo a été retiré de cet ordinateur.",
                "Albireo wurde von diesem Computer entfernt.", "Albireo è stato rimosso da questo computer.",
                "Albireo se eliminó de este equipo." } },
            { "uninstall_kept", { "The folder {d} stays, with the models and the data you keep in it.",
                "Le dossier {d} reste en place, avec les modèles et les données que vous y conservez.",
                "Der Ordner {d} bleibt bestehen, mit den Modellen und Daten, die Sie darin behalten.",
                "La cartella {d} resta al suo posto, con i modelli e i dati che vi conservate.",
                "La carpeta {d} se mantiene, con los modelos y los datos que conserva en ella." } },
            { "uninstall_progress", { "Removing Albireo", "Suppression d'Albireo", "Albireo wird entfernt",
                "Rimozione di Albireo", "Eliminando Albireo" } },
            { "not_installed", { "Albireo is not installed on this computer.",
                "Albireo n'est pas installé sur cet ordinateur.", "Albireo ist auf diesem Computer nicht installiert.",
                "Albireo non è installato su questo computer.", "Albireo no está instalado en este equipo." } },
            { "no_payload", { "This copy of the installer, kept in the folder of Albireo, only uninstalls it. To "
                "install or update Albireo, start the installer you downloaded.", "Cette copie du programme "
                "d'installation, conservée dans le dossier d'Albireo, sert uniquement à le désinstaller. Pour "
                "installer ou mettre à jour Albireo, lancez le programme d'installation téléchargé.", "Diese Kopie "
                "des Installationsprogramms im Ordner von Albireo dient nur zur Deinstallation. Starten Sie zum "
                "Installieren oder Aktualisieren von Albireo das heruntergeladene Installationsprogramm.", "Questa "
                "copia del programma di installazione, conservata nella cartella di Albireo, serve solo a "
                "disinstallarlo. Per installare o aggiornare Albireo, avviate il programma di installazione "
                "scaricato.", "Esta copia del programa de instalación, guardada en la carpeta de Albireo, solo sirve "
                "para desinstalarlo. Para instalar o actualizar Albireo, inicie el programa de instalación que "
                "descargó." } },
            // The download of the file of the models of the complete installer, missing beside it.
            { "download_title", { "Downloading the models", "Téléchargement des modèles",
                "Modelle werden heruntergeladen", "Download dei modelli", "Descargando los modelos" } },
            // {f} the file, {s} its size.
            { "download_text", { "The models that come with Albireo travel in the file {f} ({s}), which is not "
                "beside this installer. It is downloaded from the website of Cydral Technology and placed beside the "
                "installer; the installation follows.", "Les modèles livrés avec Albireo se trouvent dans le fichier "
                "{f} ({s}), absent du dossier de ce programme d'installation. Il est téléchargé depuis le site de "
                "Cydral Technology et placé à côté du programme d'installation ; l'installation suit.", "Die mit "
                "Albireo gelieferten Modelle befinden sich in der Datei {f} ({s}), die nicht neben diesem "
                "Installationsprogramm liegt. Sie wird von der Website von Cydral Technology heruntergeladen und "
                "neben das Installationsprogramm gelegt; danach folgt die Installation.", "I modelli forniti con "
                "Albireo si trovano nel file {f} ({s}), assente dalla cartella di questo programma di installazione. "
                "Viene scaricato dal sito di Cydral Technology e posto accanto al programma di installazione; segue "
                "l'installazione.", "Los modelos incluidos con Albireo están en el archivo {f} ({s}), que no está "
                "junto a este programa de instalación. Se descarga desde el sitio de Cydral Technology y se coloca "
                "junto al programa de instalación; después sigue la instalación." } },
            // {f} the file, {s} its size, {a} the address /models-url gives.
            { "download_text_from", { "The models that come with Albireo travel in the file {f} ({s}), which is "
                "not beside this installer. It is downloaded from {a} and placed beside the installer; the "
                "installation follows.", "Les modèles livrés avec Albireo se trouvent dans le fichier {f} ({s}), "
                "absent du dossier de ce programme d'installation. Il est téléchargé depuis {a} et placé à côté du "
                "programme d'installation ; l'installation suit.", "Die mit Albireo gelieferten Modelle befinden sich "
                "in der Datei {f} ({s}), die nicht neben diesem Installationsprogramm liegt. Sie wird von {a} "
                "heruntergeladen und neben das Installationsprogramm gelegt; danach folgt die Installation.",
                "I modelli forniti con Albireo si trovano nel file {f} ({s}), assente dalla cartella di questo "
                "programma di installazione. Viene scaricato da {a} e posto accanto al programma di installazione; "
                "segue l'installazione.", "Los modelos incluidos con Albireo están en el archivo {f} ({s}), que no "
                "está junto a este programa de instalación. Se descarga desde {a} y se coloca junto al programa de "
                "instalación; después sigue la instalación." } },
            { "download_starting", { "Connecting to the server", "Connexion au serveur", "Verbindung mit dem Server",
                "Connessione al server", "Conectando con el servidor" } },
            // {d} the bytes checked, {t} the bytes of the part downloaded earlier.
            { "download_checking", { "Checking the part downloaded earlier: {d} of {t}",
                "Vérification de la partie déjà téléchargée : {d} sur {t}",
                "Prüfung des bereits heruntergeladenen Teils: {d} von {t}",
                "Verifica della parte già scaricata: {d} di {t}", "Comprobando la parte ya descargada: {d} de {t}" } },
            // {d} the bytes received, {t} the size of the file, {s} the bytes per second.
            { "download_progress", { "{d} of {t} · {s}/s", "{d} sur {t} · {s}/s", "{d} von {t} · {s}/s",
                "{d} di {t} · {s}/s", "{d} de {t} · {s}/s" } },
            { "download_progress_plain", { "{d} of {t}", "{d} sur {t}", "{d} von {t}", "{d} di {t}", "{d} de {t}" } },
            { "download_left_estimating", { "estimating the time left", "estimation du temps restant",
                "Restzeit wird geschätzt", "stima del tempo rimanente", "calculando el tiempo restante" } },
            { "download_left_seconds", { "less than a minute left", "moins d'une minute restante",
                "noch weniger als eine Minute", "meno di un minuto rimanente", "menos de un minuto restante" } },
            { "download_left_minutes", { "about {m} min left", "environ {m} min restantes", "noch etwa {m} Min.",
                "circa {m} min rimanenti", "unos {m} min restantes" } },
            { "download_left_hours", { "about {h} h {m} min left", "environ {h} h {m} min restantes",
                "noch etwa {h} Std. {m} Min.", "circa {h} h {m} min rimanenti", "unas {h} h {m} min restantes" } },
            { "download_note", { "Stop closes the installer. The part downloaded stays beside it, and the next start "
                "of the installer resumes the download.", "Arrêter ferme le programme d'installation. La partie "
                "téléchargée reste à côté de lui, et le prochain lancement du programme d'installation reprend le "
                "téléchargement.", "Anhalten schließt das Installationsprogramm. Der heruntergeladene Teil bleibt "
                "daneben liegen, und der nächste Start des Installationsprogramms setzt den Download fort.",
                "Interrompi chiude il programma di installazione. La parte scaricata resta accanto ad esso, e il "
                "prossimo avvio del programma di installazione riprende il download.", "Detener cierra el programa "
                "de instalación. La parte descargada se queda junto a él, y el próximo inicio del programa de "
                "instalación reanuda la descarga." } },
            { "download_stop", { "Stop", "Arrêter", "Anhalten", "Interrompi", "Detener" } },
            { "download_stopping", { "Stopping…", "Arrêt en cours…", "Wird angehalten…", "Interruzione in corso…",
                "Deteniendo…" } },
            // {e} the reason, in English.
            { "download_failed", { "The file of the models could not be downloaded: {e}.\n\nTry again?",
                "Le fichier des modèles n'a pas pu être téléchargé : {e}.\n\nRéessayer ?",
                "Die Datei der Modelle konnte nicht heruntergeladen werden: {e}.\n\nErneut versuchen?",
                "Non è stato possibile scaricare il file dei modelli: {e}.\n\nRiprovare?",
                "No se pudo descargar el archivo de los modelos: {e}.\n\n¿Reintentar?" } },
            // {f} the file, {w} the address of the website.
            { "download_unpublished", { "The website of Cydral Technology does not offer {f}, as happens once a "
                "newer version of Albireo replaces this one. The complete installer of the current version and its "
                "file of models are on {w}.", "Le site de Cydral Technology ne propose pas {f}, comme c'est le cas dès "
                "qu'une version plus récente d'Albireo remplace celle-ci. Le programme d'installation complet de la "
                "version actuelle et son fichier de modèles se trouvent sur {w}.", "Die Website von Cydral Technology "
                "bietet {f} nicht an, wie es der Fall ist, sobald eine neuere Version von Albireo diese ersetzt. Das "
                "vollständige Installationsprogramm der aktuellen Version und seine Modelldatei finden Sie auf {w}.",
                "Il sito di Cydral Technology non offre {f}, come avviene quando una versione più recente di Albireo "
                "sostituisce questa. Il programma di installazione completo della versione attuale e il suo file dei "
                "modelli si trovano su {w}.", "El sitio de Cydral Technology no ofrece {f}, como ocurre en cuanto una "
                "versión más reciente de Albireo sustituye a esta. El programa de instalación completo de la versión "
                "actual y su archivo de modelos están en {w}." } },
            // {f} the file downloaded.
            { "download_failed_read", { "The file {f} is downloaded, but the installer cannot read it as its models. "
                "Download the complete installer again from the website.", "Le fichier {f} est téléchargé, mais le "
                "programme d'installation ne peut pas le lire comme ses modèles. Téléchargez à nouveau le programme "
                "d'installation complet depuis le site.", "Die Datei {f} ist heruntergeladen, aber das "
                "Installationsprogramm kann sie nicht als seine Modelle lesen. Laden Sie das vollständige "
                "Installationsprogramm erneut von der Website herunter.", "Il file {f} è scaricato, ma il programma "
                "di installazione non può leggerlo come i propri modelli. Scaricate di nuovo il programma di "
                "installazione completo dal sito.", "El archivo {f} se ha descargado, pero el programa de instalación "
                "no puede leerlo como sus modelos. Descargue de nuevo el programa de instalación completo desde el "
                "sitio." } },
        };

        int lang_index = 0;

        int index_of(const std::string& code)
        {
            static const char* const codes[] = { "en", "fr", "de", "it", "es" };
            for (int i = 0; i < 5; ++i)
                if (code == codes[i]) return i;
            return -1;
        }

        const std::map<std::string, const entry*>& table()
        {
            static std::map<std::string, const entry*> t;
            if (t.empty())
                for (const auto& e : entries) t[e.key] = &e;
            return t;
        }
    }

    std::string system_language()
    {
        const LANGID id = GetUserDefaultUILanguage();
        switch (PRIMARYLANGID(id))
        {
        case LANG_FRENCH: return "fr";
        case LANG_GERMAN: return "de";
        case LANG_ITALIAN: return "it";
        case LANG_SPANISH: return "es";
        default: return "en";
        }
    }

    void set_language(const std::string& code)
    {
        int i = index_of(code);
        if (i < 0) i = index_of(system_language());
        lang_index = i < 0 ? 0 : i;
    }

    std::string current_language()
    {
        static const char* const codes[] = { "en", "fr", "de", "it", "es" };
        return codes[lang_index];
    }

    std::string tr_utf8(const char* key)
    {
        const auto& t = table();
        auto it = t.find(key);
        if (it == t.end()) return key;
        const char* s = it->second->text[lang_index];
        return s && *s ? s : it->second->text[0];
    }

    std::wstring tr(const char* key)
    {
        return widen(tr_utf8(key));
    }

    namespace
    {
        void replace_marks(std::string& s, const std::string& name, const std::string& value)
        {
            const std::string mark = "{" + name + "}";
            for (size_t p = s.find(mark); p != std::string::npos; p = s.find(mark, p + value.size()))
                s.replace(p, mark.size(), value);
        }
    }

    std::wstring tr(const char* key, std::initializer_list<std::pair<const char*, std::string>> values)
    {
        std::string s = tr_utf8(key);
        for (const auto& v : values) replace_marks(s, v.first, v.second);
        return widen(s);
    }

    std::wstring tr(const std::string& key, const std::vector<std::pair<std::string, std::string>>& values)
    {
        std::string s = tr_utf8(key.c_str());
        for (const auto& v : values) replace_marks(s, v.first, v.second);
        return widen(s);
    }

    bool has_text(const std::string& key)
    {
        return table().count(key) != 0;
    }

}
